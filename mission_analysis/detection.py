"""Interchangeable image crater detectors returning source-grid detections."""
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .craters import Detections, make_box
from .illumination import luminance
from .scene import Image, number


class Detector(Protocol):
    def detect(self, image: Image) -> Detections: ...


@dataclass(frozen=True)
class ClassicalDetector:
    min_radius_px: int = 5
    max_radius_px: int = 60
    edge_threshold: float = 110
    vote_threshold: float = 24
    rim_support: float = .55

    def __post_init__(self):
        if (type(self.min_radius_px) is not int or type(self.max_radius_px) is not int
                or not 2 <= self.min_radius_px <= self.max_radius_px <= 4096):
            raise ValueError("Detector radii must be ordered integers from 2 to 4096 px")
        for key in ("edge_threshold", "vote_threshold"):
            object.__setattr__(self, key, number(getattr(self, key), key, positive=True))

        object.__setattr__(self, "rim_support", number(self.rim_support, "rim_support",
                                                       minimum=0, maximum=1))

    def detect(self, image):
        image.validate(image.grid)
        if max(image.grid.shape) > 1800:
            raise ValueError("Classical detector accepts crops up to 1800 pixels per side")
        gray = np.rint(255 * luminance(image)).astype(np.uint8)
        grid = image.grid
        boxes = []
        valid_pixels = gray[image.valid]
        if valid_pixels.size and np.ptp(valid_pixels) and min(grid.shape) >= 8:
            gray[~image.valid] = round(float(np.median(valid_pixels)))
            contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
            smooth = cv2.GaussianBlur(contrast, (5, 5), 1.2)
            # Use OpenCV's gradient Hough implementation. Its minDist suppresses
            # duplicate centers; below we also suppress strongly overlapping boxes.
            max_radius = min(self.max_radius_px, min(grid.shape) // 2)
            proposals = None
            if max_radius >= self.min_radius_px:
                proposals = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, dp=1,
                                             minDist=2 * self.min_radius_px,
                                             param1=self.edge_threshold, param2=self.vote_threshold,
                                             minRadius=self.min_radius_px, maxRadius=max_radius)
            if proposals is not None:
                edges = cv2.Canny(smooth, self.edge_threshold / 2, self.edge_threshold)
                distance_to_edge = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
                angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                cos, sin = np.cos(angles), np.sin(angles)
                for cx, cy, radius in proposals[0]:
                    x0, y0, x1, y1 = (float(v) for v in (cx - radius, cy - radius,
                                                          cx + radius, cy + radius))
                    # Proposals truncated at the image edge are unreliable. The
                    # radius search and in-bounds filter define baseline coverage limits.
                    if not (0 <= x0 < x1 <= grid.width and 0 <= y0 < y1 <= grid.height):
                        continue
                    rows = slice(int(y0), int(np.ceil(y1)))
                    cols = slice(int(x0), int(np.ceil(x1)))
                    if not image.valid[rows, cols].all():
                        continue
                    rim_rows = np.rint(cy + radius * sin - .5).astype(int).clip(0, grid.height - 1)
                    rim_cols = np.rint(cx + radius * cos - .5).astype(int).clip(0, grid.width - 1)
                    support = np.mean(distance_to_edge[rim_rows, rim_cols] <= 2)
                    if support < self.rim_support:
                        continue
                    box = make_box((x0, y0, x1, y1), grid, bbox_format="xyxy", coordinates="pixels")
                    if all(_iou(box, old) < .45 for old in boxes):
                        boxes.append(box)
        return Detections(grid, tuple(boxes), "experimental_classical_hough",
                          {"kind": "computed_predictions", "image": image.provenance,
                           "preprocessing": "luma, CLAHE, Gaussian blur, gradient Hough, Canny rim support",
                           "settings": vars(self), "output_format": "xyxy_pixels_before_scaling",
                           "opencv_version": cv2.__version__}, image.valid)


def _iou(a, b):
    overlap = (max(0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin))
               * max(0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin)))
    union = ((a.xmax - a.xmin) * (a.ymax - a.ymin)
             + (b.xmax - b.xmin) * (b.ymax - b.ymin) - overlap)
    return overlap / union
