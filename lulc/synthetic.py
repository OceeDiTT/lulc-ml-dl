"""Synthetic bitemporal 6-band scene so every notebook runs end-to-end without downloads.
Replace with your own data (see README) for real work."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

CLASS_NAMES = {1: "Water", 2: "Forest", 3: "Cropland", 4: "Built-up", 5: "Bare soil"}
CLASS_COLORS = {1: "#1f78b4", 2: "#1b7837", 3: "#d9ef8b", 4: "#d73027", 5: "#bf9b6f"}
#                    blue  green  red   nir  swir1 swir2  (surface reflectance)
SIGNATURES = {1: [.050, .060, .040, .030, .020, .010],
              2: [.030, .060, .040, .350, .170, .080],
              3: [.045, .080, .060, .380, .210, .105],
              4: [.120, .130, .140, .200, .250, .220],
              5: [.140, .160, .190, .260, .300, .260]}


def _class_field(h, w, rng, scale=18, prior=(0.10, 0.30, 0.35, 0.12, 0.13)):
    fields = np.stack([gaussian_filter(rng.standard_normal((h, w)), scale) for _ in prior])
    fields += np.log(np.asarray(prior))[:, None, None] * fields.std()
    return (fields.argmax(0) + 1).astype("uint8")


def _condition_fields(shape, rng, n=2, scale=6):
    f = np.stack([gaussian_filter(rng.standard_normal(shape), scale) for _ in range(n)])
    return f / (f.std(axis=(1, 2), keepdims=True) + 1e-9)


def _render(cls, cond, rng, gain=1.0, noise=0.015, amp=0.12):
    """Class signatures + within-class variability (cond fields) + mixed pixels + noise."""
    img = np.zeros((6,) + cls.shape, "float32")
    for c, sig in SIGNATURES.items():
        m = cls == c
        sig = np.asarray(sig, "float32")
        img[:, m] = sig[:, None] * (1 + amp * cond[0][m]) + 0.02 * cond[1][m] * (sig[:, None] > 0.1)
    img = np.stack([gaussian_filter(b, 0.8) for b in img])          # mixed pixels / PSF blur
    img += rng.normal(0, noise, img.shape).astype("float32")
    return np.clip(img * gain, 0, 1).astype("float32")


def make_scene(h=512, w=512, seed=7):
    rng = np.random.default_rng(seed)
    t1 = _class_field(h, w, rng)
    blobs = gaussian_filter(rng.standard_normal((h, w)), 12) > 0.035
    t2 = t1.copy()
    t2[blobs & (t1 == 2)] = 3            # deforestation -> cropland
    t2[blobs & (t1 == 3)] = 4            # urban expansion
    t2[blobs & (t1 == 5)] = 4
    cond1 = _condition_fields((h, w), rng)
    cond2 = 0.9 * cond1 + 0.3 * _condition_fields((h, w), rng)   # conditions mostly persist
    img1 = _render(t1, cond1, rng, gain=1.00)
    img2 = _render(t2, cond2, rng, gain=1.06)   # simulated radiometric difference between dates
    return img1, img2, t1, t2


def sample_training_squares(truth, n_per_class=25, size=7, seed=0):
    """Pure (single-class) square 'digitised polygons' -> list of (row, col, size, class)."""
    rng = np.random.default_rng(seed)
    out = []
    h, w = truth.shape
    for c in np.unique(truth):
        tries = 0
        got = 0
        while got < n_per_class and tries < 5000:
            tries += 1
            r, k = rng.integers(0, h - size), rng.integers(0, w - size)
            if (truth[r:r + size, k:k + size] == c).all():
                out.append((r, k, size, int(c))); got += 1
    return out


def write_demo_data(folder="data/demo", seed=7, h=512, w=512):
    """Write GeoTIFFs + a GeoPackage of training polygons (UTM 32N, 10 m pixels)."""
    import os
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box
    os.makedirs(folder, exist_ok=True)
    img1, img2, t1, t2 = make_scene(h, w, seed)
    transform = from_origin(400000, 5760000, 10, 10)
    prof = dict(driver="GTiff", height=h, width=w, crs="EPSG:32632", transform=transform, compress="lzw")

    def save(name, arr, dtype):
        a = arr if arr.ndim == 3 else arr[None]
        with rasterio.open(f"{folder}/{name}", "w", count=a.shape[0], dtype=dtype, **prof) as dst:
            dst.write(a.astype(dtype))
    save("s2_t1.tif", (img1 * 10000), "uint16")      # mimic Sentinel-2 L2A scaling
    save("s2_t2.tif", (img2 * 10000), "uint16")
    save("truth_t1.tif", t1, "uint8"); save("truth_t2.tif", t2, "uint8")
    save("change_truth.tif", (t1 != t2).astype("uint8") + 1, "uint8")   # 1 no change, 2 change
    for tag, truth, sd in (("t1", t1, seed), ("t2", t2, seed + 1)):
        sq = sample_training_squares(truth, seed=sd)
        geoms = [box(*rasterio.transform.xy(transform, r + s, k, offset="ul"),
                     *rasterio.transform.xy(transform, r, k + s, offset="ul")) for r, k, s, _ in sq]
        gpd.GeoDataFrame({"class_id": [c for *_, c in sq],
                          "class_name": [CLASS_NAMES[c] for *_, c in sq]},
                         geometry=geoms, crs="EPSG:32632").to_file(f"{folder}/training_{tag}.gpkg")
    return folder
