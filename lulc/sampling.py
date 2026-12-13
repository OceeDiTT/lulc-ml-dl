"""Training-sample handling: rasterising vector labels, pixel extraction, spatially blocked splits.

Convention: label rasters use 0 = unlabelled / nodata and 1..K for classes."""
from __future__ import annotations

import numpy as np


def rasterize_labels(vector_path, profile, class_field="class_id", all_touched=False):
    """Burn polygons/points (any CRS) onto the image grid. Returns uint8 (rows, cols)."""
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(vector_path).to_crs(profile["crs"])
    shapes = ((g, int(v)) for g, v in zip(gdf.geometry, gdf[class_field]) if g is not None)
    return rasterize(shapes, out_shape=(profile["height"], profile["width"]),
                     transform=profile["transform"], fill=0, dtype="uint8", all_touched=all_touched)


def extract_samples(image, labels, mask=None, max_per_class=None, seed=0):
    """Pull labelled pixels into a feature table.
    Returns X (n, bands), y (n,), rows (n,), cols (n,)."""
    valid = labels > 0
    if mask is not None:
        valid &= ~mask
    rows, cols = np.nonzero(valid)
    y = labels[rows, cols]
    if max_per_class:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            keep.append(rng.choice(idx, min(max_per_class, idx.size), replace=False))
        keep = np.sort(np.concatenate(keep))
        rows, cols, y = rows[keep], cols[keep], y[keep]
    X = image[:, rows, cols].T
    return X, y, rows, cols


def spatial_blocks(rows, cols, block_size=64):
    """Assign each sample to a square spatial block id (used as CV groups)."""
    br, bc = rows // block_size, cols // block_size
    return br * (bc.max() + 1) + bc


def spatial_split(rows, cols, y, block_size=64, test_size=0.3, seed=0):
    """Train/test split by whole spatial blocks so neighbouring (autocorrelated) pixels do not
    leak between sets. Tries to keep every class present in both sets.
    Returns boolean masks (train, test)."""
    groups = spatial_blocks(rows, cols, block_size)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    best = None
    for _ in range(200):
        ug = rng.permutation(np.unique(groups))
        test_groups = ug[: max(1, int(round(test_size * ug.size)))]
        test = np.isin(groups, test_groups)
        ok = all((y[test] == c).any() and (y[~test] == c).any() for c in classes)
        if ok:
            return ~test, test
        best = (~test, test)
    print("Warning: could not keep all classes in both splits; consider a smaller block_size.")
    return best


def class_counts(y, class_names=None):
    import pandas as pd
    u, n = np.unique(y, return_counts=True)
    names = [class_names.get(int(c), str(c)) if class_names else str(c) for c in u]
    return pd.DataFrame({"class": u, "name": names, "n": n})
