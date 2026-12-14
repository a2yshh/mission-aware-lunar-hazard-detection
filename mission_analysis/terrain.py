"""Physical terrain analysis of aligned elevation cells."""
import numpy as np

ELEVATION_TO_M = {"m": 1.0, "km": 1000.0, "cm": .01}


def prepare_terrain(layer, grid):
    if grid.unit != "m":
        raise ValueError("DEM requires physical horizontal spacing dx_m and dy_m")
    if layer.unit not in ELEVATION_TO_M:
        raise ValueError("DEM elevation unit must be m, km or cm")
    if min(grid.shape) < 2:
        raise ValueError("DEM needs at least two cells on each axis to compute slope")
    elevation = layer.array_for(grid, "DEM") * ELEVATION_TO_M[layer.unit]
    with np.errstate(over="ignore", invalid="ignore"):
        dz_dy, dz_dx = np.gradient(elevation, grid.sy, grid.sx)
        slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    if np.isinf(elevation).any() or np.isinf(dz_dx).any() or np.isinf(dz_dy).any():
        raise ValueError("DEM values exceed the supported numerical range")
    return elevation, slope


def measure_terrain(elevation, slope, cells, grid):
    z, angles = elevation[cells], slope[cells]
    if not np.isfinite(z).all() or not np.isfinite(angles).all():
        return None, "terrain_nodata"
    rows, cols = cells
    if z.size < 3:
        return None, "terrain_resolution_insufficient"
    # Center and use column/row units for conditioning. The span of the plane
    # is unchanged because x and y each have a constant physical scale.
    matrix = np.column_stack((cols - cols.mean(), rows - rows.mean(), np.ones(z.size)))
    centered = z - z[0]
    fit, _, rank, _ = np.linalg.lstsq(matrix, centered, rcond=None)
    if rank < 3:
        return None, "terrain_resolution_insufficient"
    residual = centered - matrix @ fit
    magnitude = float(np.max(np.abs(residual)))
    roughness = magnitude * float(np.sqrt(np.mean((residual / magnitude) ** 2))) if magnitude else 0.0
    if not np.isfinite(roughness):
        return None, "terrain_resolution_insufficient"
    return {"max_slope_deg": float(angles.max()), "roughness_m": roughness}, None
