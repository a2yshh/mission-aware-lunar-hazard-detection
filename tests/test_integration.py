import csv
import json
from pathlib import Path
import subprocess
import sys
from io import BytesIO

import cv2
import numpy as np
from PIL import Image as PilImage
from streamlit.testing.v1 import AppTest

from mission_analysis.demo import demo_scene, demo_settings
from mission_analysis.detection import ClassicalDetector
from mission_analysis.inputs import load_config
from mission_analysis.learned import LunarYoloDetector
from mission_analysis.pipeline import Scene, Settings, assess
from mission_analysis.scene import Grid, Image

ROOT = Path(__file__).resolve().parents[1]


def test_classical_detector_uses_image_and_accepts_valid_empty_result():
    grid = Grid("rings", 140, 100)
    rgb = np.full((*grid.shape, 3), 45, dtype=np.uint8)
    valid = np.ones(grid.shape, dtype=bool)
    detector = ClassicalDetector()
    blank = detector.detect(Image(grid, rgb.copy(), valid, {"name": "blank"}))
    cv2.circle(rgb, (57, 53), 19, (226, 226, 226), 3)
    marked_image = Image(grid, rgb, valid, {"name": "ring"})
    marked = detector.detect(marked_image)
    assert blank.status == "valid_empty"
    assert marked.status == "valid_with_detections"
    assert any(box.xmin < 57 < box.xmax and box.ymin < 53 < box.ymax for box in marked.boxes)
    report = assess(Scene(grid, marked_image, marked), Settings(mode="limited")).report
    assert report["assessment_mode"] == "limited"
    assert report["provenance"]["illumination"]["method"] == "image_brightness_snapshot_proxy"


def test_cli_demo_and_export_match_shared_pipeline(tmp_path):
    demo = tmp_path / "demo"
    configured = tmp_path / "configured"
    for args, destination in ((["demo"], demo),
                              (["analyze", "--config", "configs/demo.yaml"], configured)):
        task = subprocess.run([sys.executable, "-m", "mission_analysis.cli", *args,
                               "--output", str(destination)], cwd=ROOT, text=True, capture_output=True)
        assert task.returncode == 0, task.stderr
        assert "eligible" in task.stdout
    expected = assess(demo_scene(), demo_settings()).report
    report = json.loads((demo / "assessment.json").read_text(encoding="utf-8"))
    assert report == expected
    for artifact in ("assessment.json", "candidates.csv", "map.png"):
        assert (demo / artifact).read_bytes() == (configured / artifact).read_bytes()
    with (demo / "candidates.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(expected["candidates"])
    ranked = sorted((row for row in rows if row["rank"]), key=lambda row: int(row["rank"]))
    assert [row["id"] for row in ranked] == expected["rankings"]["standard"]
    assert all(row["status"] == "eligible" for row in ranked)
    assert PilImage.open(BytesIO((demo / "map.png").read_bytes())).format == "PNG"


def test_legacy_csv_is_supported_on_explicit_assumed_canvas():
    scene, settings = load_config(ROOT / "configs" / "legacy.yaml")
    assert scene.image is None
    assert len(scene.detections.boxes) == 115
    report = assess(scene, settings).report
    assert report["scene"]["distance_unit"] == "px"
    assert "detection_interpretation_unverified" in report["flags"]


def test_optional_model_missing_asset_is_reported_without_inference(tmp_path):
    from mission_analysis.inputs import run_detector

    scene = demo_scene()
    run_detector(scene, LunarYoloDetector(tmp_path / "missing.pt"))
    assert scene.detections is None
    assert "checkpoint missing" in scene.detector_error


def test_streamlit_demo_ranks_and_compares():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}["Eligible footprints"] == "51"
    comparison = app.dataframe[0].value
    assert comparison.loc[1, "First footprint"] != comparison.loc[2, "First footprint"]
    app.selectbox(key="result_mission").set_value("solar_rover").run()
    assert not app.exception
    assert app.selectbox(key="result_mission").value == "solar_rover"



def test_file_configuration_with_physical_rasters(tmp_path):
    import pytest
    import yaml

    shape = (16, 24)
    np.save(tmp_path / "dem.npy", np.zeros(shape))
    np.save(tmp_path / "light.npy", np.full(shape, .8))
    np.save(tmp_path / "mask.npy", np.ones(shape, dtype=bool))
    (tmp_path / "boxes.csv").write_text("xmin,ymin,xmax,ymax\n", encoding="utf-8")
    alignment = dict(scene_id="uploaded", orientation="upper_left_x_right_y_down",
                     alignment="declared_same_grid")
    config = {
        "scene": dict(scene_id="uploaded", height=16, width=24, dx_m=2, dy_m=1),
        "detections": dict(alignment, path="boxes.csv", coordinates="pixels", bbox_format="xyxy",
                           coverage_path="mask.npy"),
        "dem": dict(alignment, path="dem.npy", unit="m"),
        "illumination": dict(alignment, path="light.npy", unit="fraction"),
        "settings": {"radius": 3, "spacing": 8},
    }
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    scene, options = load_config(path)
    report = assess(scene, options).report
    assert report["assessment_mode"] == "full"
    assert report["scene"]["distance_unit"] == "m"
    assert report["eligible_count"] == 12
    assert report["candidates"][0]["illuminated_fraction"] == pytest.approx(.8)
    assert report["provenance"]["detections"]["inputs"]["coverage_source"]["name"] == "mask.npy"
    config["illumination"]["scene_id"] = "unrelated"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="matching scene_id"):
        load_config(path)


def test_map_passes_opaque_source_pixels_to_renderer(monkeypatch):
    from matplotlib.axes import Axes
    from mission_analysis.exports import map_png

    show = Axes.imshow
    observed = []

    def record(self, pixels, *args, **kwargs):
        observed.append(np.array(pixels))
        return show(self, pixels, *args, **kwargs)

    monkeypatch.setattr(Axes, "imshow", record)
    scene = demo_scene()
    map_png(assess(scene, demo_settings()))
    assert np.array_equal(observed[0][:, :, :3], scene.image.rgb)
    assert np.all(observed[0][:, :, 3] == 255)


def test_ml_split_keeps_overlapping_scene_crops_together(tmp_path):
    from scripts.prepare_yolo_split import make_split

    root = tmp_path / "lunar-yolo"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    manifest = tmp_path / "manifest.csv"
    rows = ["image,source_scene"]
    for i in range(8):
        stem = f"tile{i}"
        (root / "images" / f"{stem}.png").touch()
        (root / "labels" / f"{stem}.txt").touch()
        rows.append(f"images/{stem}.png,region{i // 2}")
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    output = tmp_path / "split"
    first = make_split(manifest, root, output, 23)
    assert first == make_split(manifest, root, output, 23)
    for split, groups in first.items():
        listing = (output / f"{split}.txt").read_text().splitlines()
        samples = {Path(item).stem for item in listing}
        assert samples == {f"tile{i}" for i in range(8) if f"region{i // 2}" in groups}
