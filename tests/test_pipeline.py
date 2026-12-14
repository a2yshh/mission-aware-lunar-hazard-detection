from dataclasses import replace
import math

import numpy as np
import pytest

from mission_analysis.craters import Box, Detections
from mission_analysis.demo import demo_scene, demo_settings
from mission_analysis.pipeline import Scene, Settings, assess
from mission_analysis.scene import Grid, Layer
from mission_analysis.terrain import measure_terrain, prepare_terrain
from mission_analysis.candidates import footprint_cells


def full_scene(boxes=()):
    grid = Grid("full", 32, 16, 1, 1)
    return Scene(grid, detections=Detections(grid, tuple(boxes), "supplied_predictions", {}),
                 dem=Layer(grid, np.zeros(grid.shape), "m", "supplied_elevation", {}),
                 illumination=Layer(grid, np.ones(grid.shape), "fraction", "supplied_illumination", {}))


def settings(**changes):
    return replace(Settings(radius=3, spacing=8, crater_buffer=1, clearance_target=6,
                            separation=0), **changes)


def test_full_box_rejects_off_center_hazard_in_every_mission():
    scene = full_scene([Box(6.5, 3, 12, 5)])
    report = assess(scene, settings()).report
    site = report["candidates"][0]
    assert (site["x"], site["y"]) == (4, 4)
    assert site["crater_clearance"] == -.5
    assert site["status"] == "rejected"
    assert site["reasons"] == ["crater_overlap"]
    assert site["component_scores"]["terrain"] == site["component_scores"]["illumination"] == 100
    assert not site["mission_scores"]
    assert all(site["id"] not in ranking for ranking in report["rankings"].values())


def test_margin_keeps_nearby_candidate_out_of_ranking():
    scene = full_scene([Box(7.5, 3, 8, 5)])
    site = assess(scene, settings()).report["candidates"][0]
    assert site["crater_clearance"] == .5
    assert site["reasons"] == ["crater_safety_buffer"]


def test_boundary_and_nodata_within_footprint():
    scene = full_scene()
    scene.dem.values[4, 6] = np.nan
    scene.illumination.values[3, 14] = np.nan
    report = assess(scene, settings()).report
    assert report["candidates"][0]["reasons"] == ["terrain_nodata"]
    assert report["candidates"][1]["reasons"] == ["illumination_nodata"]
    crossing = assess(scene, settings(radius=5)).report
    assert "footprint_outside_scene" in crossing["candidates"][0]["reasons"]


def test_partial_detection_coverage_is_a_hard_ranking_exclusion():
    scene = full_scene()
    coverage = np.ones(scene.grid.shape, dtype=bool)
    coverage[3, 6] = False
    scene.detections = replace(scene.detections, coverage=coverage)
    result = assess(scene, settings(mode="limited")).report["candidates"][0]
    assert not result["eligible"]
    assert result["reasons"] == ["detection_coverage_missing"]
    assert "crater_safety" not in result["component_scores"]


@pytest.mark.parametrize("incline", [0, .3])
def test_planar_slope_and_detrended_roughness_with_nonuniform_spacing(incline):
    grid = Grid("incline", 31, 19, 2, 5)
    row, col = np.indices(grid.shape)
    elev = 10 + incline * (col * 2 + row * 5)
    dem = Layer(grid, elev / 1000, "km", "supplied_elevation", {})
    elevations, slopes = prepare_terrain(dem, grid)
    actual, errors = measure_terrain(elevations, slopes, footprint_cells(grid, 30, 42, 12), grid)
    assert errors is None
    assert actual["max_slope_deg"] == pytest.approx(math.degrees(math.atan(incline * math.sqrt(2))))
    assert actual["roughness_m"] == pytest.approx(0.0, abs=1e-11)


def test_off_center_terrain_limit_rejects():
    scene = full_scene()
    scene.dem.values[4, 6] = 1.0
    site = assess(scene, settings()).report["candidates"][0]
    assert "slope_above_limit" in site["reasons"]
    assert site["status"] == "rejected"


def test_roughness_limit_rejects_independently():
    scene = full_scene()
    scene.dem.values[4, 6] = 1.0
    site = assess(scene, settings(max_slope_deg=89, max_roughness_m=.01)).report["candidates"][0]
    assert site["reasons"] == ["roughness_above_limit"]
    assert not site["eligible"]


def test_empty_missing_and_failed_detections_are_distinct():
    scene = full_scene()
    empty = assess(scene, settings()).report
    assert empty["provenance"]["detections"]["status"] == "valid_empty"
    assert "no_detections_in_declared_coverage" in empty["flags"]
    assert empty["candidates"][0]["crater_clearance"] is None
    scene.detections = None
    missing = assess(scene, settings(mode="limited")).report
    assert missing["provenance"]["detections"]["status"] == "missing"
    assert not any(missing["rankings"].values())
    scene.detector_error = "model checkpoint missing"
    failed = assess(scene, settings()).report
    assert failed["provenance"]["detections"]["status"] == "failed"
    assert "detections_failed" in failed["candidates"][0]["reasons"]
    assert not any(failed["rankings"].values())


@pytest.mark.parametrize("layer", ["dem", "illumination"])
def test_missing_layer_requires_explicit_limited_mode(layer):
    scene = full_scene()
    setattr(scene, layer, None)
    full = assess(scene, settings()).report
    limited = assess(scene, settings(mode="limited")).report
    component = "terrain" if layer == "dem" else layer
    assert len(full["missing_components"]) == 1
    assert full["assessment_mode"] == "insufficient_data"
    assert not any(full["rankings"].values())
    assert limited["assessment_mode"] == "limited"
    assert limited["missing_components"] == [component]
    assert limited["effective_weights"]["standard"][component] == 0
    assert sum(limited["effective_weights"]["standard"].values()) == pytest.approx(1)
    assert all(limited["rankings"].values())
    assert component not in limited["candidates"][0]["component_scores"]


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf])
def test_invalid_footprint_radius(value):
    with pytest.raises(ValueError, match="radius"):
        Settings(radius=value)


def test_rejects_incompatible_grids_units_and_illumination_range():
    scene = full_scene()
    scene.dem = replace(scene.dem, grid=replace(scene.grid, scene_id="other"))
    with pytest.raises(ValueError, match="grid metadata"):
        assess(scene, settings())
    with pytest.raises(ValueError, match="both dx_m and dy_m"):
        Grid("partial scale", 40, 30, 1)
    scene = full_scene()
    scene.dem = replace(scene.dem, unit="px")
    with pytest.raises(ValueError, match="DEM elevation unit"):
        assess(scene, settings())
    scene = full_scene()
    scene.illumination.values[1, 1] = 1.2
    with pytest.raises(ValueError, match="fractions"):
        assess(scene, settings())


def test_mission_prefers_different_sites_without_changing_eligibility():
    # Two candidate centers. East is brighter and steeper; west is flat and dim.
    scene = full_scene()
    scene.grid = grid = Grid("tradeoff", 24, 12, 1, 1)
    east_slope = np.maximum(0, np.indices(grid.shape)[1] - 12) * np.tan(np.deg2rad(9))
    scene.dem = Layer(grid, east_slope, "m", "supplied_elevation", {})
    scene.illumination = Layer(grid, np.where(np.indices(grid.shape)[1] < 12, .2, .85),
                               "fraction", "supplied_illumination", {})
    scene.detections = Detections(grid, (), "supplied_predictions", {})
    report = assess(scene, settings(spacing=12, top_k=2)).report
    west, east = report["candidates"]
    assert west["eligible"] and east["eligible"]
    assert report["rankings"]["solar_rover"] == [east["id"], west["id"]]
    assert report["rankings"]["science"] == [west["id"], east["id"]]


def test_spatial_separation_and_equal_score_tie_break():
    report = assess(full_scene(), settings(separation=16, top_k=3)).report
    ranking = report["rankings"]["standard"]
    assert ranking == ["r00001c00001", "r00001c00003"]
    assert ranking == report["rankings"]["science"]


def test_restrictive_demo_and_repeatability():
    defaults = demo_settings()
    initial = assess(demo_scene(), defaults).report
    assert initial == assess(demo_scene(), defaults).report
    assert initial["rankings"]["solar_rover"][0] != initial["rankings"]["science"][0]
    restricted = assess(demo_scene(), replace(defaults, crater_buffer=200, clearance_target=230)).report
    assert restricted["outcome"] == "no_eligible_candidates"
    assert restricted["eligible_count"] == 0
    assert not any(restricted["rankings"].values())
    assert restricted["rejection_counts"]["crater_overlap"] > 0
