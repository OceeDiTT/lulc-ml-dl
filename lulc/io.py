"""Raster I/O, band stacking, tiling and normalisation."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window


def read_raster(path, bands=None, dtype="float32"):
    """Read a raster into a (bands, rows, cols) array. Returns (array, profile, nodata_mask)."""
    with rasterio.open(path) as src:
        arr = src.read(bands) if bands else src.read()
        profile = src.profile.copy()
        nodata = src.nodata
    arr = arr.astype(dtype)
    mask = np.zeros(arr.shape[1:], bool)
    if nodata is not None:
        mask = np.any(arr == nodata, axis=0)
    mask |= np.any(~np.isfinite(arr), axis=0)
    return arr, profile, mask


def write_raster(path, arr, profile, dtype=None, nodata=None, colormap=None):
    """Write a 2-D or 3-D array using a reference profile (CRS/transform are kept)."""
    if arr.ndim == 2:
        arr = arr[None]
    p = profile.copy()
    p.update(driver="GTiff", count=arr.shape[0], dtype=dtype or str(arr.dtype),
             compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    p["nodata"] = nodata
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(p["dtype"]))
        if colormap and arr.shape[0] == 1:
            dst.write_colormap(1, colormap)


def stack_bands(paths, out_path=None, ref_index=0, resampling=Resampling.bilinear):
    """Stack single-band rasters onto the grid of paths[ref_index] (e.g. 20 m S2 bands -> 10 m grid)."""
    with rasterio.open(paths[ref_index]) as ref:
        profile = ref.profile.copy()
        h, w, transform, crs = ref.height, ref.width, ref.transform, ref.crs
    stack = np.zeros((len(paths), h, w), "float32")
    for i, p in enumerate(paths):
        with rasterio.open(p) as src:
            reproject(rasterio.band(src, 1), stack[i], src_transform=src.transform, src_crs=src.crs,
                      dst_transform=transform, dst_crs=crs, resampling=resampling)
    if out_path:
        write_raster(out_path, stack, profile, dtype="float32")
    return stack, profile


def block_windows(height, width, block=512):
    """Yield rasterio Windows covering an image in blocks."""
    for r in range(0, height, block):
        for c in range(0, width, block):
            yield Window(c, r, min(block, width - c), min(block, height - r))


def percentile_stats(arr, mask=None, low=2, high=98, sample=200_000, seed=0):
    """Per-band robust min/max computed on a random pixel sample."""
    b = arr.shape[0]
    flat = arr.reshape(b, -1)
    valid = np.ones(flat.shape[1], bool) if mask is None else ~mask.ravel()
    idx = np.flatnonzero(valid)
    if idx.size > sample:
        idx = np.random.default_rng(seed).choice(idx, sample, replace=False)
    vals = flat[:, idx]
    return {"low": np.percentile(vals, low, axis=1).astype("float32"),
            "high": np.percentile(vals, high, axis=1).astype("float32")}


def normalize(arr, stats):
    """Scale each band to ~[0, 1] with stats from percentile_stats (reuse the SAME stats for all dates)."""
    lo, hi = stats["low"][:, None, None], stats["high"][:, None, None]
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1).astype("float32")


def to_rgb(arr, rgb=(2, 1, 0), low=2, high=98):
    """Quick contrast-stretched RGB (rows, cols, 3) for display; rgb are 0-based band indices."""
    img = arr[list(rgb)]
    out = np.zeros(img.shape, "float32")
    for i in range(3):
        lo, hi = np.nanpercentile(img[i], [low, high])
        out[i] = np.clip((img[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.moveaxis(out, 0, -1)
