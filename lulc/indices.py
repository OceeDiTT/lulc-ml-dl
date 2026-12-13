"""Spectral indices. `bands` maps names to 0-based indices in the stack, e.g.
SENTINEL2 = dict(blue=0, green=1, red=2, nir=3, swir1=4, swir2=5)."""
from __future__ import annotations

import numpy as np

SENTINEL2_6 = dict(blue=0, green=1, red=2, nir=3, swir1=4, swir2=5)   # B2,B3,B4,B8,B11,B12
LANDSAT89_6 = dict(blue=0, green=1, red=2, nir=3, swir1=4, swir2=5)   # B2..B7


def _nd(a, b):
    return (a - b) / (a + b + 1e-6)


INDEX_FUNCS = {
    "NDVI":  lambda s: _nd(s["nir"], s["red"]),
    "NDWI":  lambda s: _nd(s["green"], s["nir"]),                 # McFeeters 1996
    "MNDWI": lambda s: _nd(s["green"], s["swir1"]),               # Xu 2006
    "NDBI":  lambda s: _nd(s["swir1"], s["nir"]),                 # Zha et al. 2003
    "NBR":   lambda s: _nd(s["nir"], s["swir2"]),
    "SAVI":  lambda s: 1.5 * (s["nir"] - s["red"]) / (s["nir"] + s["red"] + 0.5 + 1e-6),
    "EVI":   lambda s: 2.5 * (s["nir"] - s["red"]) / (s["nir"] + 6 * s["red"] - 7.5 * s["blue"] + 1 + 1e-6),
    "BSI":   lambda s: _nd(s["swir1"] + s["red"], s["nir"] + s["blue"]),
}


def compute_indices(arr, bands, names=("NDVI", "MNDWI", "NDBI", "SAVI")):
    """Return (len(names), rows, cols) array. Reflectance should be scaled to 0-1 (S2 L2A: DN/10000)."""
    s = {k: arr[v].astype("float32") for k, v in bands.items()}
    out = np.stack([INDEX_FUNCS[n](s) for n in names]).astype("float32")
    return np.clip(out, -1.5, 1.5)


def add_indices(arr, bands, names=("NDVI", "MNDWI", "NDBI", "SAVI")):
    """Append indices to the band stack; returns (stack, feature_names)."""
    feats = [f"B{i}" for i in range(arr.shape[0])] + list(names)
    return np.concatenate([arr, compute_indices(arr, bands, names)]), feats
