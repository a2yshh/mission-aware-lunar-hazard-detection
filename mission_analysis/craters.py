"""Explicit CSV decoding into full bounding boxes in scene distance units."""
import csv
from dataclasses import dataclass
import io
from hashlib import sha256
from pathlib import Path

import numpy as np

from .scene import Grid, number

FORMATS = ("xyxy", "xywh", "cxcywh")
COLUMNS = {"xyxy": ("xmin", "ymin", "xmax", "ymax"),
           "xywh": ("xmin", "ymin", "width", "height"),
           "cxcywh": ("center_x", "center_y", "width", "height")}


@dataclass(frozen=True)
class Box:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float | None = None


def make_box(values, grid, *, bbox_format, coordinates, confidence=None):
    if bbox_format not in FORMATS:
        raise ValueError("Declare bbox_format as xyxy, xywh or cxcywh")
    if coordinates not in ("normalized", "pixels"):
        raise ValueError("Declare coordinates as normalized or pixels")
    a, b, c, d = (number(value, "box coordinate") for value in values)
    if coordinates == "normalized":
        a, b, c, d = a * grid.width, b * grid.height, c * grid.width, d * grid.height
    if bbox_format == "xywh":
        c, d = a + c, b + d
    elif bbox_format == "cxcywh":
        a, b, c, d = a - c / 2, b - d / 2, a + c / 2, b + d / 2
    width, height = grid.width, grid.height
    if a >= c or b >= d:
        raise ValueError("box must have positive extents")
    # Allow tiny division/arithmetic error when a box touches an image edge.
    if not (-1e-9 <= a < c <= width + 1e-9 and -1e-9 <= b < d <= height + 1e-9):
        raise ValueError("box is outside declared image bounds")
    a, b, c, d = max(0, a), max(0, b), min(width, c), min(height, d)
    if a >= c or b >= d:
        raise ValueError("box must have positive in-bounds extents")
    conf = None if confidence is None else number(confidence, "confidence", minimum=0, maximum=1)
    return Box(a * grid.sx, b * grid.sy, c * grid.sx, d * grid.sy, conf)


@dataclass(frozen=True)
class Detections:
    grid: Grid
    boxes: tuple[Box, ...]
    method: str
    provenance: dict
    coverage: np.ndarray | None = None

    @property
    def status(self):
        return "valid_with_detections" if self.boxes else "valid_empty"

    def validate(self, grid):
        if self.grid != grid:
            raise ValueError("Detection grid metadata must match the study scene")
        for box in self.boxes:
            if not (0 <= box.xmin < box.xmax <= grid.extent[1]
                    and 0 <= box.ymin < box.ymax <= grid.extent[2]):
                raise ValueError("Canonical detection box is outside scene bounds or has invalid extents")
            if box.confidence is not None:
                number(box.confidence, "confidence", minimum=0, maximum=1)
        if self.coverage is not None and (self.coverage.shape != grid.shape
                                          or self.coverage.dtype != np.bool_):
            raise ValueError("Detection coverage must be a boolean mask on the scene grid")


def load_craters(csv_path, grid, *, bbox_format, coordinates, provenance, coverage=None):
    """Load a CSV path or UTF-8 bytes; headers are case-insensitive."""
    if bbox_format not in FORMATS:
        raise ValueError("Declare bbox_format as xyxy, xywh or cxcywh")
    if coordinates not in ("normalized", "pixels"):
        raise ValueError("Declare coordinates as normalized or pixels")
    if isinstance(csv_path, bytes):
        raw = csv_path
    else:
        raw = Path(csv_path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = {field.strip().lower(): field for field in (reader.fieldnames or ())}
    if len(headers) != len(reader.fieldnames or ()):
        raise ValueError("Detection CSV has duplicate column names")
    names = COLUMNS[bbox_format]
    if not set(names) <= headers.keys():
        names = ("x", "y", "w", "h")
    if not set(names) <= headers.keys():
        raise ValueError(f"Detection CSV requires {COLUMNS[bbox_format]} or X,Y,W,H")
    boxes = []
    for row in reader:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("row does not match the CSV header")
            confidence = row.get(headers.get("confidence")) or None
            boxes.append(make_box((row[headers[name]] for name in names), grid,
                                  bbox_format=bbox_format, coordinates=coordinates,
                                  confidence=confidence))
        except ValueError as error:
            raise ValueError(f"Detection CSV line {reader.line_num}: {error}") from error
    metadata = dict(provenance, sha256=sha256(raw).hexdigest(), bbox_format=bbox_format,
                    coordinates=coordinates, coverage="mask" if coverage is not None else
                    "declared full scene")
    return Detections(grid, tuple(boxes), "supplied_predictions", metadata, coverage)
