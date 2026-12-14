"""Reproducible analytic rasters representing a fictitious scene."""
from hashlib import sha256

import numpy as np

from .craters import load_craters
from .pipeline import Scene, Settings
from .scene import Grid, Image, Layer


DEMO_ID = "synthetic_v1"


def _generated(values, description):
    return {"kind": "synthetic", "generator": "mission_analysis.demo.demo_scene",
            "scene_version": DEMO_ID, "description": description,
            "array_sha256": sha256(values.astype(values.dtype.newbyteorder("<")).tobytes()).hexdigest()}


def demo_settings():
    return Settings(radius=6, spacing=12, crater_buffer=2, clearance_target=23,
                    separation=24, max_slope_deg=15, max_roughness_m=.5)


def demo_scene():
    grid = Grid(DEMO_ID, 120, 72, 1.0, 1.0)
    y, x = np.indices(grid.shape, dtype=float)
    x += .5
    y += .5
    dem = np.maximum(0, x - 60) * np.tan(np.deg2rad(9.0))
    illumination = np.where(x < 60, .20, .85)
    radius = np.hypot(x - 54, y - 30)
    rim = np.exp(-((radius - 8.5) / 1.35) ** 2)
    shadow = np.exp(-(radius / 6.5) ** 2)
    texture = 5 * np.sin(.73 * x + .41 * y) + 3 * np.cos(.19 * x - .87 * y)
    gray = np.clip(68 + 100 * illumination + 65 * rim - 62 * shadow + texture, 0, 255)
    rgb = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
    image = Image(grid, rgb, np.ones(grid.shape, dtype=bool),
                  _generated(rgb, "Display texture and analytic crater rim"))
    detections = load_craters(b"xmin,ymin,xmax,ymax\n45,21,63,39\n", grid, bbox_format="xyxy",
                               coordinates="pixels",
                               provenance={"kind": "synthetic", "source": "analytic crater box"})
    elevation = Layer(grid, dem, "m", "supplied_elevation",
                      _generated(dem, "Flat western plane and 9-degree eastern plane"))
    light = Layer(grid, illumination, "fraction", "supplied_illumination",
                  _generated(illumination, "Assigned 0.20 west and 0.85 east for comparison"))
    return Scene(grid, image, detections, elevation, light, kind="synthetic")
