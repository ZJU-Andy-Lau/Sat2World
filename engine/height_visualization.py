"""Prediction-derived elevation colors shared by geometry evaluation outputs."""

import numpy as np
from PIL import Image


_STOPS = np.array([[8, 25, 100], [0, 110, 195], [0, 185, 190],
                   [83, 193, 65], [255, 236, 45]], dtype=np.float64)
_LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_STOPS)), channel)
                 for channel in _STOPS.T], axis=-1).round().astype(np.uint8)


def height_range(values, valid):
    values = np.asarray(values)
    good = np.asarray(valid, dtype=bool) & np.isfinite(values)
    if not good.any():
        return None
    z = values[good]
    return float(z.min()), float(z.max())


def height_image(values, valid, limits):
    """Map heights to deep blue, cyan, green and yellow, masking invalid pixels."""
    values = np.asarray(values)
    good = np.asarray(valid, dtype=bool) & np.isfinite(values)
    rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
    if limits is not None and good.any():
        lo, hi = limits
        z = values[good].astype(np.float64)
        if hi > lo:
            scaled = (z - lo) / (hi - lo)
        else:
            scaled = np.where(z < lo, 0., np.where(z > hi, 1., .5))
        rgb[good] = _LUT[np.rint(np.clip(scaled, 0., 1.) * 255).astype(np.uint8)]
    return Image.fromarray(rgb)
