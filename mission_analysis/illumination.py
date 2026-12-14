"""Aligned supplied illumination fractions and an image brightness snapshot proxy."""
import numpy as np

from .scene import Layer


def luminance(image):
    # Display-space luma for 8-bit RGB, without radiometric calibration.
    return image.rgb @ np.array([.2126, .7152, .0722]) / 255


def brightness_layer(image, threshold):
    values = (luminance(image) >= threshold).astype(float)
    values[~image.valid] = np.nan
    return Layer(image.grid, values, "fraction", "image_brightness_snapshot_proxy",
                 {"kind": "proxy", "threshold": threshold, "image": image.provenance})


def illumination_values(layer, grid):
    values = layer.array_for(grid, "illumination")
    if layer.unit != "fraction" or np.any((values < 0) | (values > 1)):
        raise ValueError("Illumination requires fractions in [0, 1] and unit 'fraction'")
    return values
