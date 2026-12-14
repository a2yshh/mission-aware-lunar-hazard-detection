"""Shared analysis for the CLI, web API and Python callers."""
from collections import Counter
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
import platform

import numpy as np

from .candidates import footprint_cells, grid_centers, nearest_clearance, select_sites
from .craters import Detections
from .illumination import brightness_layer, illumination_values
from .scene import Grid, Image, Layer, number
from .scoring import MISSION_WEIGHTS, normalize_weights, weighted_score
from .terrain import measure_terrain, prepare_terrain


@dataclass(frozen=True)
class Settings:
    radius: float = 6
    spacing: float = 12
    crater_buffer: float = 2
    clearance_target: float = 24
    max_slope_deg: float = 15
    max_roughness_m: float = .5
    top_k: int = 5
    separation: float = 18
    mode: str = "full"
    shadow_threshold: float = .35
    mission: str = "standard"
    mission_weights: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("radius", "spacing", "clearance_target", "max_roughness_m"):
            object.__setattr__(self, name, number(getattr(self, name), name, positive=True))
        for name in ("crater_buffer", "separation"):
            object.__setattr__(self, name, number(getattr(self, name), name, minimum=0))
        for name, upper in (("max_slope_deg", 90), ("shadow_threshold", 1)):
            object.__setattr__(self, name, number(getattr(self, name), name, maximum=upper,
                                                 minimum=0, positive=name == "max_slope_deg"))
        if self.clearance_target <= self.crater_buffer:
            raise ValueError("clearance_target must exceed crater_buffer")
        if type(self.top_k) is not int or not 1 <= self.top_k <= 100:
            raise ValueError("top_k must be an integer from 1 to 100")
        if self.mode not in ("full", "limited"):
            raise ValueError("mode must be full or limited")
        if not isinstance(self.mission_weights, dict):
            raise ValueError("mission_weights must be a mapping of profile names to weights")
        for name, weights in self.mission_weights.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Mission profile names must be nonempty strings")
            normalize_weights(weights)
        if self.mission not in (MISSION_WEIGHTS | self.mission_weights):
            raise ValueError(f"Unknown mission profile {self.mission!r}")


@dataclass
class Scene:
    grid: Grid
    image: Image | None = None
    detections: Detections | None = None
    dem: Layer | None = None
    illumination: Layer | None = None
    kind: str = "user_supplied"
    detector_error: str | None = None


@dataclass
class Analysis:
    report: dict
    scene: Scene
    slope: np.ndarray | None
    illumination: Layer | None


def assess(scene, settings):
    grid, image, detections = scene.grid, scene.image, scene.detections
    if image is not None:
        image.validate(grid)
    if detections is not None:
        detections.validate(grid)
    illumination = scene.illumination
    if illumination is None and image is not None:
        illumination = brightness_layer(image, settings.shadow_threshold)
    light = illumination_values(illumination, grid) if illumination is not None else None
    elevation, slope = prepare_terrain(scene.dem, grid) if scene.dem is not None else (None, None)
    missing = [name for name, data in (("crater_safety", detections), ("terrain", elevation),
                                      ("illumination", light)) if data is None]
    detection_status = detections.status if detections is not None else (
        "failed" if scene.detector_error else "missing")
    flags = list(missing)
    if detection_status == "valid_empty":
        flags.append("no_detections_in_declared_coverage")
    if illumination is not None and illumination.method == "image_brightness_snapshot_proxy":
        flags.append("illumination_is_brightness_proxy")
    if detections is not None and detections.method.startswith("experimental"):
        flags.append("experimental_crater_detector")
    if detections is not None and detections.provenance.get("interpretation"):
        flags.append("detection_interpretation_unverified")
    if scene.kind == "synthetic":
        flags.append("synthetic_demo")
    if "crater_safety" in missing or (missing and settings.mode == "full"):
        mode = "insufficient_data"
    else:
        mode = "limited" if missing else "full"

    profiles = MISSION_WEIGHTS | settings.mission_weights
    normalized = {name: normalize_weights(weights) for name, weights in profiles.items()}
    effective = {}
    for name, profile in normalized.items():
        available = {key: value if key not in missing else 0 for key, value in profile.items()}
        effective[name] = (normalize_weights(available) if mode != "insufficient_data"
                           and any(available.values()) else {})
    bounds = np.array([(b.xmin, b.ymin, b.xmax, b.ymax) for b in detections.boxes]
                      if detections is not None else [])
    candidates = []
    rejection_counts = Counter()
    for site_id, x, y in grid_centers(grid, settings.spacing):
        site = dict(id=site_id, x=x, y=y, coordinate_unit=grid.unit,
                    assessment_mode=mode, flags=flags, status="eligible", eligible=False,
                    reasons=[], crater_clearance=None, max_slope_deg=None, roughness_m=None,
                    illuminated_fraction=None, component_scores={}, mission_scores={})
        reasons = site["reasons"]
        scores = site["component_scores"]
        hard_failure = False
        if detections is None:
            reasons.append(f"detections_{detection_status}")
        else:
            clearance = nearest_clearance(x, y, settings.radius, bounds)
            site["crater_clearance"] = clearance
            if clearance is None:
                # No known exclusion within valid reported coverage.
                scores["crater_safety"] = 100.0
            else:
                if clearance <= 0:
                    reasons.append("crater_overlap")
                elif clearance < settings.crater_buffer:
                    reasons.append("crater_safety_buffer")
                hard_failure = bool(reasons)
                fraction = (clearance - settings.crater_buffer) / (
                    settings.clearance_target - settings.crater_buffer)
                scores["crater_safety"] = 100 * min(1.0, max(0.0, fraction))

        if (x - settings.radius < 0 or x + settings.radius > grid.extent[1]
                or y - settings.radius < 0 or y + settings.radius > grid.extent[2]):
            hard_failure = True
            reasons.append("footprint_outside_scene")
        elif any(data is not None for data in (image, elevation, light)) or (
            detections is not None and detections.coverage is not None
        ):
            cells = footprint_cells(grid, x, y, settings.radius)
            if image is not None and not image.valid[cells].all():
                reasons.append("image_nodata")
            if detections is not None and detections.coverage is not None:
                if not detections.coverage[cells].all():
                    reasons.append("detection_coverage_missing")
                    scores.pop("crater_safety", None)
            if elevation is not None:
                terrain, issue = measure_terrain(elevation, slope, cells, grid)
                if issue:
                    reasons.append(issue)
                else:
                    site.update(terrain)
                    slope_ratio = terrain["max_slope_deg"] / settings.max_slope_deg
                    roughness_ratio = terrain["roughness_m"] / settings.max_roughness_m
                    if slope_ratio > 1:
                        reasons.append("slope_above_limit")
                        hard_failure = True
                    if roughness_ratio > 1:
                        reasons.append("roughness_above_limit")
                        hard_failure = True
                    scores["terrain"] = 100 * max(0.0, 1 - max(slope_ratio, roughness_ratio))
            if light is not None:
                values = light[cells]
                if not np.isfinite(values).all():
                    reasons.append("illumination_nodata")
                else:
                    site["illuminated_fraction"] = float(values.mean())
                    scores["illumination"] = 100 * site["illuminated_fraction"]

        if settings.mode == "full":
            reasons.extend(f"{name}_unavailable" for name in missing if name != "crater_safety")
        if reasons:
            site["status"] = "rejected" if hard_failure else "insufficient_data"
            rejection_counts.update(reasons)
        else:
            site["eligible"] = True
            for name, weights in effective.items():
                if not weights:
                    continue
                active = {key: weights[key] for key in scores}
                score, contributions = weighted_score(scores, active)
                site["mission_scores"][name] = {"score": score, "contributions": contributions}
        candidates.append(site)

    rankings = {name: select_sites(candidates, name, settings.top_k, settings.separation)
                for name in profiles}
    eligible_count = sum(site["eligible"] for site in candidates)
    if rankings[settings.mission]:
        outcome = "recommendations_available" if mode == "full" else "limited_ranking_available"
    else:
        outcome = ("no_eligible_candidates" if not eligible_count
                   else "no_positive_weight_for_available_components")
    report = {
        "schema_version": 1, "scene": dict(grid.metadata(), kind=scene.kind),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": version("matplotlib")},
        "settings": asdict(settings), "assessment_mode": mode, "outcome": outcome,
        "units": {"coordinates_and_clearance": grid.unit, "slope": "deg", "roughness": "m",
                  "illumination": "fraction", "scores": "0 to 100"},
        "provenance": {
            "image": image.provenance if image is not None else None,
            "detections": {"status": detection_status, "error": scene.detector_error,
                           "method": detections.method if detections is not None else None,
                           "inputs": detections.provenance if detections is not None else None},
            "terrain": {"method": "DEM gradient and local plane residual RMS",
                        "elevation_unit": scene.dem.unit, "inputs": scene.dem.provenance}
            if scene.dem is not None else None,
            "illumination": {"method": illumination.method, "inputs": illumination.provenance}
            if illumination is not None else None,
        },
        "limitations": ["Research screening with prototype thresholds",
                        "Detections can miss hazards, including when the accepted set is empty",
                        "Brightness proxies describe one image and are sensitive to albedo and exposure",
                        "Science profile weights terrain suitability; geological value is unmeasured"],
        "flags": flags, "missing_components": missing, "normalized_weights": normalized,
        "effective_weights": effective, "rejection_counts": dict(rejection_counts),
        "detection_boxes": [asdict(box) for box in detections.boxes] if detections is not None else [],
        "eligible_count": eligible_count, "rankings": rankings, "candidates": candidates,
    }
    return Analysis(report, scene, slope, illumination)
