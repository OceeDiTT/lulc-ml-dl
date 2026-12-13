"""Load config.yaml and expose helpers used by every notebook."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def find_root(start=None):
    p = Path(start or os.getcwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "config.yaml").exists():
            return q
    raise FileNotFoundError("config.yaml not found in this folder or any parent")


def load_config(path=None):
    root = find_root() if path is None else Path(path).resolve().parent
    with open(path or root / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["root"] = root
    for k, v in cfg["paths"].items():                 # resolve relative paths against project root
        if v:
            cfg["paths"][k] = str(root / v)
    os.makedirs(cfg["paths"]["out_dir"], exist_ok=True)
    cfg["class_names"] = {int(k): v[0] for k, v in cfg["classes"].items()}
    cfg["class_colors"] = {int(k): v[1] for k, v in cfg["classes"].items()}
    cfg["pixel_area_ha"] = cfg["pixel_size_m"] ** 2 / 10_000
    if cfg.get("use_demo_data") and not os.path.exists(cfg["paths"]["image_t1"]):
        from .synthetic import write_demo_data
        write_demo_data(os.path.dirname(cfg["paths"]["image_t1"]))
        print("Synthetic demo data written to", os.path.dirname(cfg["paths"]["image_t1"]))
    return cfg


def out(cfg, name):
    return os.path.join(cfg["paths"]["out_dir"], name)


def load_reflectance(cfg, key):
    """Read an image from config and convert DN -> reflectance."""
    from .io import read_raster
    arr, prof, mask = read_raster(cfg["paths"][key])
    arr = arr / cfg["reflectance_scale"] + cfg["reflectance_offset"]
    return arr, prof, mask


def class_cmap(cfg):
    """Matplotlib colormap + norm for class maps (0 = nodata shown transparent/white)."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    codes = sorted(cfg["class_colors"])
    cmap = ListedColormap(["#ffffff"] + [cfg["class_colors"][c] for c in codes])
    vals = [0] + codes
    bounds = [vals[0] - 0.5] + [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])] + [vals[-1] + 0.5]
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def rasterio_colormap(cfg):
    from matplotlib.colors import to_rgb
    return {c: tuple(int(255 * v) for v in to_rgb(h)) + (255,) for c, h in cfg["class_colors"].items()}
