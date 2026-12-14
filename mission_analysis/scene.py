"""Shared image-edge coordinates and aligned raster inputs."""
from dataclasses import asdict, dataclass
import math

import numpy as np


def number(value, name, *, minimum=None, maximum=None, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0 or minimum is not None and value < minimum:
        raise ValueError(f"{name} must be {'positive' if positive else f'at least {minimum}'}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


@dataclass(frozen=True)
class Grid:
    scene_id: str
    width: int
    height: int
    dx_m: float | None = None
    dy_m: float | None = None

    def __post_init__(self):
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a nonempty string")
        for name in ("width", "height"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"scene {name} must be a positive integer")
        if self.width * self.height > 16_000_000:
            raise ValueError("Use cropped scenes of at most 16 million pixels")
        if (self.dx_m is None) != (self.dy_m is None):
            raise ValueError("Provide both dx_m and dy_m, or neither for pixel units")
        if self.dx_m is not None:
            for name in ("dx_m", "dy_m"):
                spacing = number(getattr(self, name), name, minimum=1e-9, maximum=1e9)
                object.__setattr__(self, name, spacing)

    @property
    def sx(self):
        return self.dx_m if self.dx_m is not None else 1.0

    @property
    def sy(self):
        return self.dy_m if self.dy_m is not None else 1.0

    @property
    def unit(self):
        return "m" if self.dx_m is not None else "px"

    @property
    def shape(self):
        return self.height, self.width

    @property
    def extent(self):
        return (0, self.width * self.sx, self.height * self.sy, 0)

    def metadata(self):
        return dict(asdict(self), distance_unit=self.unit, origin="upper_left_image_edge",
                    x_direction="right", y_direction="down", pixel_center_offset=0.5)


@dataclass(frozen=True)
class Layer:
    grid: Grid
    values: np.ndarray
    unit: str
    method: str
    provenance: dict

    def array_for(self, grid, name):
        if self.grid != grid:
            raise ValueError(f"{name} grid metadata must match the study scene")
        if self.values.shape != grid.shape:
            raise ValueError(f"{name} shape {self.values.shape} must match scene {grid.shape}")
        if self.values.dtype.kind not in "iufb":
            raise ValueError(f"{name} must be a numerical raster")
        if np.isinf(self.values).any():
            raise ValueError(f"{name} contains infinite values")
        return self.values.astype(float, copy=False)


@dataclass(frozen=True)
class Image:
    grid: Grid
    rgb: np.ndarray
    valid: np.ndarray
    provenance: dict

    def validate(self, grid):
        if (self.grid != grid or self.rgb.shape != (*grid.shape, 3)
                or self.valid.shape != grid.shape):
            raise ValueError("Image dimensions and grid must match the study scene")
        if self.rgb.dtype != np.uint8 or self.valid.dtype != np.bool_:
            raise ValueError("Image must use uint8 RGB with a boolean coverage mask")
