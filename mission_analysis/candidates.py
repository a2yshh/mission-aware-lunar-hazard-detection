"""Deterministic candidate grid, disk geometry and recommendation separation."""
import math

import numpy as np


def grid_centers(grid, spacing):
    # Keep one center on an axis when the spacing is larger than its extent.
    axes = []
    for size in grid.extent[1:3]:
        if size / spacing > 20_000:
            raise ValueError("Grid is too fine. Increase candidate spacing")
        count = max(1, math.ceil(size / spacing - .5))
        axes.append((np.arange(count) + .5) * spacing if spacing < size
                    else np.array([size / 2]))
    xs, ys = axes
    if len(xs) * len(ys) > 20_000:
        raise ValueError("Grid exceeds 20,000 candidates. Increase candidate spacing")
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            yield f"r{row + 1:05d}c{col + 1:05d}", float(x), float(y)


def footprint_cells(grid, x, y, radius):
    """Indices of all cells intersecting the disk, including cells touched at the edge."""
    cols = np.arange(max(0, math.ceil((x - radius) / grid.sx) - 1),
                     min(grid.width, math.floor((x + radius) / grid.sx) + 1))
    rows = np.arange(max(0, math.ceil((y - radius) / grid.sy) - 1),
                     min(grid.height, math.floor((y + radius) / grid.sy) + 1))
    dx = np.maximum(0, np.maximum(cols * grid.sx - x, x - (cols + 1) * grid.sx))
    dy = np.maximum(0, np.maximum(rows * grid.sy - y, y - (rows + 1) * grid.sy))
    rr, cc = np.where(np.hypot(dx[None, :], dy[:, None]) <= radius)
    return rows[rr], cols[cc]


def nearest_clearance(x, y, radius, bounds):
    if not len(bounds):
        return None
    dx = np.maximum(0, np.maximum(bounds[:, 0] - x, x - bounds[:, 2]))
    dy = np.maximum(0, np.maximum(bounds[:, 1] - y, y - bounds[:, 3]))
    return float(np.min(np.hypot(dx, dy))) - radius


def select_sites(candidates, mission, count, separation):
    ordered = sorted((site for site in candidates if mission in site["mission_scores"]),
                     key=lambda site: (-site["mission_scores"][mission]["score"], site["id"]))
    selected = []
    for site in ordered:
        if all(math.hypot(site["x"] - other["x"], site["y"] - other["y"]) >= separation
               for other in selected):
            selected.append(site)
            if len(selected) == count:
                break
    return [site["id"] for site in selected]
