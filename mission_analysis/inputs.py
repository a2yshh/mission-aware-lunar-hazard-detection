"""Shared decoders, provenance and YAML configuration."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import csv

import cv2
import numpy as np
from PIL import Image as PilImage
import yaml

from .craters import load_craters
from .detection import ClassicalDetector
from .learned import LunarYoloDetector
from .pipeline import Scene, Settings
from .scene import Grid, Image, Layer, number

ORIENTATION = "upper_left_x_right_y_down"


def source_record(data, name, kind="user_supplied", **extra):
    return dict(name=str(name), kind=kind, sha256=sha256(data).hexdigest(), **extra)


def decode_image(data, grid, name, provenance=None):
    try:
        with PilImage.open(BytesIO(data)) as loaded:
            if loaded.size != (grid.width, grid.height):
                raise ValueError(f"Image dimensions {loaded.size} must match the declared "
                                 f"scene {(grid.width, grid.height)}")
            if loaded.getexif().get(274, 1) != 1:
                raise ValueError("Bake EXIF orientation into the image and register the layers to it")
            if loaded.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
                raise ValueError("Export imagery as 8-bit grayscale or RGB(A) before analysis")
            if getattr(loaded, "is_animated", False):
                raise ValueError("Use a single-frame image")
            rgba = np.asarray(loaded.convert("RGBA"))
    except OSError as error:
        raise ValueError(f"Could not read image {name}: {error}") from error
    return Image(grid, rgba[:, :, :3], rgba[:, :, 3] == 255,
                 source_record(data, name, **(provenance or {})))


def apply_nodata(data, nodata):
    values = data.astype(float) if data.dtype.kind in "iufb" else None
    if values is None or values.ndim != 2:
        raise ValueError("Array must be a two-dimensional numeric raster")
    if nodata is not None:
        values[values == number(nodata, "nodata")] = np.nan
    return values


def read_layer(data, grid, name, *, unit, method, nodata=None, provenance=None):
    if not data.startswith(b"\x93NUMPY"):
        raise ValueError(f"{name} must be a single NumPy .npy array")
    try:
        array = np.load(BytesIO(data), allow_pickle=False)
    except (EOFError, OSError, ValueError) as error:
        raise ValueError(f"Could not read array {name}: {error}") from error
    layer = Layer(grid, apply_nodata(array, nodata), unit, method,
                  source_record(data, name, nodata=nodata, **(provenance or {})))
    layer.array_for(grid, name)
    return layer


def detection_coverage(data, grid, name):
    layer = read_layer(data, grid, name, unit="mask", method="supplied_coverage")
    if not np.isin(layer.values, [0, 1]).all():
        raise ValueError("Detection coverage must contain only 1 (known) and 0 (unknown)")
    return layer.values.astype(bool)


def run_detector(scene, detector):
    if scene.image is None:
        raise ValueError("An image is required to run a detector")
    try:
        scene.detections = detector.detect(scene.image)
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        scene.detections = None
        # Distinct failed status prevents even limited recommendations.
        scene.detector_error = str(error)
    else:
        scene.detector_error = None


def _require_alignment(spec, grid, label):
    if (spec.pop("scene_id", None) != grid.scene_id
            or spec.pop("orientation", None) != ORIENTATION
            or spec.pop("alignment", None) != "declared_same_grid"):
        raise ValueError(f"{label} must declare the matching scene_id, orientation and "
                         "alignment: declared_same_grid")


def _checked_keys(mapping, allowed, label):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a mapping")
    extra = mapping.keys() - set(allowed)
    if extra:
        raise ValueError(f"Unknown {label} keys: {', '.join(sorted(map(str, extra)))}")
    return dict(mapping)


def _asset(specification, base, grid, label, keys):
    spec = _checked_keys(specification, (*keys, "path", "scene_id", "orientation",
                                          "alignment", "provenance"), label)
    _require_alignment(spec, grid, label)
    declared_path = spec.pop("path", None)
    if not isinstance(declared_path, str) or not declared_path:
        raise ValueError(f"{label} requires a file path")
    path = base / declared_path
    notes = spec.pop("provenance", {})
    notes = _checked_keys(notes, ("kind", "source", "interpretation", "license"), f"{label} provenance")
    return path.read_bytes(), declared_path, notes, spec


def load_config(path):
    from .demo import demo_scene, demo_settings

    path = Path(path)
    config = _checked_keys(yaml.safe_load(path.read_text(encoding="utf-8")),
                           ("demo", "scene", "settings", "image", "detections", "detector",
                            "dem", "illumination"), "configuration")
    settings = config.pop("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("settings must be a mapping")
    demo = config.pop("demo", None)
    if demo is not None:
        if demo != "synthetic_v1" or config:
            raise ValueError("The synthetic_v1 demo accepts only settings overrides")
        return demo_scene(), Settings(**(asdict(demo_settings()) | settings))
    metadata = config.pop("scene", None)
    grid = Grid(**_checked_keys(metadata, ("scene_id", "width", "height", "dx_m", "dy_m"),
                                "scene"))
    scene = Scene(grid)
    base = path.parent
    if "image" in config:
        data, name, notes, _ = _asset(config["image"], base, grid, "image", ())
        scene.image = decode_image(data, grid, name, notes)
    if "detections" in config:
        if "detector" in config:
            raise ValueError("Choose supplied detections or an image detector, using one per run")
        data, name, notes, spec = _asset(config["detections"], base, grid, "detections",
                                          ("bbox_format", "coordinates", "coverage_path"))
        coverage = None
        coverage_path = spec.pop("coverage_path", None)
        provenance = dict(notes, name=name)
        if coverage_path is not None:
            if not isinstance(coverage_path, str) or not coverage_path:
                raise ValueError("coverage_path must be a file path")
            raw = (base / coverage_path).read_bytes()
            coverage = detection_coverage(raw, grid, coverage_path)
            provenance["coverage_source"] = source_record(raw, coverage_path)
        scene.detections = load_craters(data, grid, bbox_format=spec.get("bbox_format"),
                                        coordinates=spec.get("coordinates"), provenance=provenance,
                                        coverage=coverage)
    if "detector" in config:
        spec = _checked_keys(config["detector"], ("backend", "settings"), "detector")
        backend = spec.get("backend")
        if backend == "classical":
            detector = ClassicalDetector(**(spec.get("settings", {})))
        elif backend == "lunar_yolo":
            detector_settings = dict(spec.get("settings", {}))
            detector_settings["weights"] = base / detector_settings.get("weights", "../models/best.pt")
            detector = LunarYoloDetector(**detector_settings)
        else:
            raise ValueError("detector backend must be classical or lunar_yolo")
        run_detector(scene, detector)
    for key, method in (("dem", "supplied_elevation"), ("illumination", "supplied_illumination")):
        if key in config:
            data, name, notes, spec = _asset(config[key], base, grid, key, ("unit", "nodata"))
            setattr(scene, key, read_layer(data, grid, name, method=method, unit=spec.get("unit"),
                                           nodata=spec.get("nodata"), provenance=notes))
    return scene, Settings(**settings)


INPUT_ERRORS = (OSError, ValueError, TypeError, csv.Error, yaml.YAMLError)
