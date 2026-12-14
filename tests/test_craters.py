import math

import pytest

from mission_analysis.craters import Box, load_craters, make_box
from mission_analysis.scene import Grid
from mission_analysis.scoring import calculate_site_score, normalize_weights


@pytest.mark.parametrize(("fmt", "values"), [
    ("xyxy", [20, 20, 60, 40]),
    ("xywh", [20, 20, 40, 20]),
    ("cxcywh", [40, 30, 40, 20]),
])
def test_canonical_geometry_with_unequal_scales(fmt, values):
    grid = Grid("wide", 200, 100, 2, 3)
    box = make_box(values, grid, bbox_format=fmt, coordinates="pixels")
    normalized = [value / scale for value, scale in zip(values, (200, 100, 200, 100))]
    second = make_box(normalized, grid, bbox_format=fmt, coordinates="normalized")
    assert box == second == Box(40, 60, 120, 120)


@pytest.mark.parametrize(("data", "error"), [
    (b"X,Y,W,H\nNaN,1,10,10\n", "finite"),
    (b"X,Y,W,H\n1,1,Inf,10\n", "finite"),
    (b"X,Y,W,H\n1,1,1,10\n", "positive extents"),
    (b"X,Y,W,H\n1,1,-1,10\n", "positive extents"),
    (b"X,Y,W,H\n1,1,100,10\n", "image bounds"),
    (b"X,Y,W,H\n1,1,10\n", "CSV line 2"),
    (b"X,Y,H\n1,1,10\n", "requires"),
    (b"X,Y,W,H,confidence\n1,1,10,10,3\n", "confidence"),
    (b"X,Y,W,H,W\n1,1,10,10,11\n", "duplicate"),
])
def test_bad_boxes(data, error):
    with pytest.raises(ValueError, match=error):
        load_craters(data, Grid("test", 40, 40), bbox_format="xyxy",
                     coordinates="pixels", provenance={})


def test_declared_format_and_input_provenance():
    grid = Grid("test", 40, 40)
    data = b"X,Y,W,H,confidence\n1,1,10,10,0.7\n"
    with pytest.raises(ValueError, match="bbox_format"):
        load_craters(data, grid, bbox_format=None, coordinates="pixels", provenance={})
    result = load_craters(data, grid, bbox_format="xyxy", coordinates="pixels",
                          provenance={"source": "unit test"})
    assert result.boxes == (Box(1, 1, 10, 10, .7),)
    assert result.provenance["source"] == "unit test"
    assert len(result.provenance["sha256"]) == 64


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1, 100.01])
def test_invalid_scores(bad):
    with pytest.raises(ValueError, match="score"):
        calculate_site_score(bad, 100, 100)


@pytest.mark.parametrize("weights", [
    {"crater_safety": -1, "terrain": 0, "illumination": 0},
    {"crater_safety": 0, "terrain": 0, "illumination": 0},
    {"crater_safety": 1, "terrain": math.inf, "illumination": 0},
    {"crater_safety": 1, "terrain": 0},
])
def test_invalid_mission_weights(weights):
    with pytest.raises(ValueError, match="[Ww]eight"):
        normalize_weights(weights)


def test_weights_normalize_and_scoring_preserves_precision():
    assert normalize_weights(dict(crater_safety=5, terrain=3, illumination=2)) == {
        "crater_safety": .5, "terrain": .3, "illumination": .2}
    assert calculate_site_score(80, 100, 20, "science") == 76
    assert calculate_site_score(80, 100, 20.001, "science") == pytest.approx(76.0002)
