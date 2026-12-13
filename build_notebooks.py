"""Regenerates notebooks/*.ipynb (run: python build_notebooks.py)."""
import nbformat as nbf

SETUP = r'''import sys, os, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())
sys.path.insert(0, str(ROOT))
from lulc import config as C, io, indices, sampling, ml, metrics, change
warnings.filterwarnings("ignore", category=UserWarning)
cfg = C.load_config(ROOT / "config.yaml")
CN, CMAP_NORM = cfg["class_names"], C.class_cmap(cfg)
LABELS = sorted(CN)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(s.strip()) if t == "md" else nbf.v4.new_code_cell(s.strip())
               for t, s in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


NB = {}

# ================================================================================== 01
NB["01_data_preparation"] = [
("md", r'''# 01 · Data preparation
Loads the bitemporal image stacks, normalises them, computes spectral indices, rasterises the
training polygons and builds a **spatially blocked** train/test split.

**Input expectations** (set in `config.yaml`)
* Two multiband GeoTIFFs on the *same grid* (CRS, resolution, extent), e.g. Sentinel-2 L2A
  B2, B3, B4, B8, B11, B12 resampled to 10 m, cloud-masked, ideally from the same season.
* Training polygons or points (GeoPackage/Shapefile/GeoJSON) with an integer class field.

With `use_demo_data: true` a synthetic 5-class scene is generated so everything runs immediately.'''),
("code", SETUP),
("md", "## 1. Load imagery"),
("code", r'''img1, prof, mask1 = C.load_reflectance(cfg, "image_t1")
img2, prof2, mask2 = C.load_reflectance(cfg, "image_t2")
assert img1.shape == img2.shape and prof["transform"] == prof2["transform"], "t1/t2 must share a grid"
nodata = mask1 | mask2
print("shape (bands, rows, cols):", img1.shape, "| CRS:", prof["crs"], "| pixel:", prof["transform"].a, "m")
print("nodata pixels:", int(nodata.sum()))

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, im, t in zip(ax, (img1, img2), ("Date 1", "Date 2")):
    a.imshow(io.to_rgb(im, cfg["rgb_bands"])); a.set_title(t); a.axis("off")
plt.tight_layout()'''),
("md", r'''> **Your own band files?** If each band is a separate file (e.g. S2 `.jp2` at 10 m and 20 m),
> stack them onto the 10 m grid first:
> ```python
> stack, prof = io.stack_bands(["B02.jp2","B03.jp2","B04.jp2","B08.jp2","B11.jp2","B12.jp2"],
>                              out_path="data/s2_t1.tif", ref_index=0)
> ```'''),
("md", r'''## 2. Normalisation statistics
Robust 2–98 % percentiles computed over **both dates together** and reused everywhere, so both
images are scaled identically (essential for change detection and for applying a model across dates).'''),
("code", r'''stats = io.percentile_stats(np.concatenate([img1, img2], axis=2),
                            mask=np.concatenate([nodata, nodata], axis=1))
np.savez(C.out(cfg, "norm_stats.npz"), **stats)
pd.DataFrame(stats, index=[f"B{i}" for i in range(img1.shape[0])]).round(4)'''),
("md", "## 3. Spectral indices and feature stacks"),
("code", r'''feat1, feat_names = indices.add_indices(img1, cfg["band_map"], cfg["indices"])
feat2, _ = indices.add_indices(img2, cfg["band_map"], cfg["indices"])
for f, name in ((feat1, "features_t1.tif"), (feat2, "features_t2.tif")):
    io.write_raster(C.out(cfg, name), f, prof, dtype="float32")
json.dump(feat_names, open(C.out(cfg, "feature_names.json"), "w"))
print(feat_names)

n_idx = len(cfg["indices"])
fig, ax = plt.subplots(1, n_idx, figsize=(4 * n_idx, 4))
for i, a in enumerate(np.atleast_1d(ax)):
    im = a.imshow(feat1[img1.shape[0] + i], cmap="RdYlGn", vmin=-1, vmax=1)
    a.set_title(cfg["indices"][i] + " (t1)"); a.axis("off")
plt.colorbar(im, ax=ax, shrink=0.7);'''),
("md", "## 4. Training samples"),
("code", r'''lab1 = sampling.rasterize_labels(cfg["paths"]["training_t1"], prof, cfg["class_field"])
lab2 = sampling.rasterize_labels(cfg["paths"]["training_t2"], prof, cfg["class_field"])
print(sampling.class_counts(lab1[lab1 > 0], CN).to_string(index=False))

cmap, norm = CMAP_NORM
fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(io.to_rgb(img1, cfg["rgb_bands"]))
ax.imshow(np.ma.masked_equal(lab1, 0), cmap=cmap, norm=norm, interpolation="nearest")
ax.set_title("Training polygons (t1)"); ax.axis("off");'''),
("md", r'''### Spectral separability
Overlapping signatures warn you early which classes will be confused.'''),
("code", r'''X_all, y_all, _, _ = sampling.extract_samples(img1, lab1, nodata)
band_lbl = list(cfg["band_map"].keys())
fig, ax = plt.subplots(figsize=(8, 4))
for c in LABELS:
    m, s = X_all[y_all == c].mean(0), X_all[y_all == c].std(0)
    ax.plot(band_lbl, m, "-o", color=cfg["class_colors"][c], label=CN[c])
    ax.fill_between(band_lbl, m - s, m + s, color=cfg["class_colors"][c], alpha=0.15)
ax.set_ylabel("Reflectance"); ax.legend(); ax.set_title("Class signatures (mean ± 1 sd)");'''),
("md", r'''## 5. Spatially blocked train/test split
Random pixel splits put neighbouring, near-identical pixels in both sets and inflate accuracy
(spatial autocorrelation; see Ploton et al. 2020, *Nat. Commun.*). Whole blocks go to train **or** test.'''),
("code", r'''mcfg = cfg["ml"]
samples = {}
for tag, feat, lab in (("t1", feat1, lab1), ("t2", feat2, lab2)):
    X, y, r, c = sampling.extract_samples(feat, lab, nodata, max_per_class=mcfg["max_samples_per_class"])
    tr, te = sampling.spatial_split(r, c, y, block_size=mcfg["spatial_block_px"], test_size=mcfg["test_size"])
    np.savez(C.out(cfg, f"samples_{tag}.npz"), X=X, y=y, rows=r, cols=c, train=tr, test=te)
    samples[tag] = (r, c, tr, te)
    print(f"{tag}: {tr.sum()} train / {te.sum()} test pixels")

r, c, tr, te = samples["t1"]
fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(io.to_rgb(img1, cfg["rgb_bands"]), alpha=0.6)
ax.scatter(c[tr], r[tr], s=1, c="tab:blue", label="train"); ax.scatter(c[te], r[te], s=1, c="tab:red", label="test")
ax.legend(markerscale=8); ax.set_title("Spatial split (t1)"); ax.axis("off");'''),
("md", "Outputs written to `outputs/`: `norm_stats.npz`, `features_t*.tif`, `feature_names.json`, `samples_t*.npz`. → Continue with **02**."),
]

# ================================================================================== 02
NB["02_ml_classification"] = [
("md", r'''# 02 · Machine-learning classification
Compares the most widely validated pixel classifiers for LULC:

| Model | Why it's here |
|---|---|
| **Random Forest** | De-facto standard; robust, little tuning (Belgiu & Drăguţ 2016) |
| **SVM (RBF)** | Strong with small training sets (Mountrakis et al. 2011) |
| **XGBoost / LightGBM** | Gradient boosting; often top accuracy on tabular features |
| **k-NN** | Simple baseline |

Evaluation uses the **spatially independent** test set from notebook 01.'''),
("code", SETUP),
("code", r'''feat1, prof, _ = io.read_raster(C.out(cfg, "features_t1.tif"))
feat2, _, _ = io.read_raster(C.out(cfg, "features_t2.tif"))
feat_names = json.load(open(C.out(cfg, "feature_names.json")))
nodata = ~np.isfinite(feat1).all(0) | ~np.isfinite(feat2).all(0)
S = {t: dict(np.load(C.out(cfg, f"samples_{t}.npz"))) for t in ("t1", "t2")}
s = S["t1"]; X, y, tr, te = s["X"], s["y"], s["train"], s["test"]
print(X.shape, "features:", feat_names)'''),
("md", "## 1. Train and compare models"),
("code", r'''import time
results, models, reports = [], {}, {}
for name in cfg["ml"]["models"]:
    t0 = time.time()
    m = ml.get_model(name).fit(X[tr], y[tr])
    rep = metrics.accuracy_report(y[te], m.predict(X[te]), LABELS, CN)
    models[name], reports[name] = m, rep
    results.append({"model": name, **rep["summary"], "fit_s": time.time() - t0})
res = pd.DataFrame(results).set_index("model").sort_values("macro_F1", ascending=False)
res.round(3)'''),
("code", r'''fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4))
for a, (name, rep) in zip(np.atleast_1d(axes), reports.items()):
    metrics.plot_confusion_matrix(rep["confusion_matrix"], ax=a, title=f"{name}  OA={rep['summary']['OA']:.2f}")
plt.tight_layout()
best_name = res.index[0]
print("Best model:", best_name)
reports[best_name]["per_class"].round(3)'''),
("md", r'''## 2. Hyper-parameter tuning (spatial group CV)
`GroupKFold` over spatial blocks prevents the tuning from overfitting to autocorrelated pixels.'''),
("code", r'''if cfg["ml"]["tune"]:
    groups = sampling.spatial_blocks(S["t1"]["rows"][tr], S["t1"]["cols"][tr], cfg["ml"]["spatial_block_px"])
    search = ml.tune_model(best_name, X[tr], y[tr], groups, n_iter=cfg["ml"]["tune_iter"], cv=4)
    print("best params:", search.best_params_, "| CV macro-F1:", round(search.best_score_, 3))
    tuned = search.best_estimator_
    rep = metrics.accuracy_report(y[te], tuned.predict(X[te]), LABELS, CN)
    print("test (spatial hold-out):", {k: round(v, 3) for k, v in rep["summary"].items()})
    if rep["summary"]["macro_F1"] >= res.loc[best_name, "macro_F1"]:
        models[best_name] = tuned
best = models[best_name]'''),
("md", "## 3. Feature importance"),
("code", r'''from sklearn.inspection import permutation_importance
pi = permutation_importance(best, X[te], y[te], scoring="f1_macro", n_repeats=5, random_state=0, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=feat_names).sort_values()
imp.plot.barh(figsize=(6, 4), title=f"Permutation importance ({best_name}, test set)");'''),
("md", r'''## 4. Wall-to-wall maps for both dates
Each date gets its own model trained on its own samples (more robust than transferring a single
model across dates, unless you have strong radiometric normalisation).'''),
("code", r'''import joblib
from sklearn.base import clone
maps, conf = {}, {}
for tag, feat in (("t1", feat1), ("t2", feat2)):
    st = S[tag]
    m = best if tag == "t1" else clone(best).fit(st["X"][st["train"]], st["y"][st["train"]])
    if tag == "t2":
        r2 = metrics.accuracy_report(st["y"][st["test"]], m.predict(st["X"][st["test"]]), LABELS, CN)
        print("t2 test:", {k: round(v, 3) for k, v in r2["summary"].items()})
    m.fit(st["X"], st["y"])                    # final model on all samples
    cmap_, prob = ml.predict_image(m, feat, nodata, proba=True)
    maps[tag], conf[tag] = cmap_, prob.max(0)
    io.write_raster(C.out(cfg, f"lulc_{tag}_{best_name}.tif"), cmap_, prof, "uint8", nodata=0,
                    colormap=C.rasterio_colormap(cfg))
    io.write_raster(C.out(cfg, f"confidence_{tag}_{best_name}.tif"), conf[tag], prof, "float32")
    joblib.dump(m, C.out(cfg, f"model_{tag}_{best_name}.joblib"))
json.dump({"best_model": best_name}, open(C.out(cfg, "ml_best.json"), "w"))'''),
("code", r'''cmap, norm = CMAP_NORM
fig, ax = plt.subplots(2, 2, figsize=(10, 10))
for i, tag in enumerate(("t1", "t2")):
    ax[i, 0].imshow(maps[tag], cmap=cmap, norm=norm, interpolation="nearest"); ax[i, 0].set_title(f"LULC {tag} ({best_name})")
    im = ax[i, 1].imshow(conf[tag], cmap="magma", vmin=0.3, vmax=1); ax[i, 1].set_title(f"Confidence {tag}")
for a in ax.ravel(): a.axis("off")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=cfg["class_colors"][c], label=CN[c]) for c in LABELS], loc="lower center", ncol=len(LABELS))
plt.colorbar(im, ax=ax[:, 1], shrink=0.5);'''),
("code", r'''# Demo only: the synthetic scene has a known truth
if cfg["use_demo_data"]:
    truth, _, _ = io.read_raster(cfg["paths"]["dense_labels_t1"])
    rep = metrics.accuracy_report(truth[0].ravel().astype(int), maps["t1"].ravel(), LABELS, CN)
    print("Wall-to-wall vs truth:", {k: round(v, 3) for k, v in rep["summary"].items()})'''),
("md", r'''**Tip – object-based post-processing.** A 3×3 majority filter
(`scipy.ndimage.generic_filter` or `skimage.filters.rank.modal`) removes salt-and-pepper noise;
re-assess accuracy afterwards (notebook 04). → Continue with **03** (deep learning) or **04** (accuracy).'''),
]

# ================================================================================== 03
NB["03_dl_segmentation"] = [
("md", r'''# 03 · Deep-learning semantic segmentation
Fully convolutional networks from
[`segmentation_models_pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch):
**U-Net** (Ronneberger 2015), **U-Net++**, **DeepLabV3+** (Chen 2018), **FPN**, **PSPNet**, with
ImageNet-pretrained encoders (ResNet, EfficientNet …). smp adapts the first conv to 6+ bands.

**Labels.** CNNs learn spatial context, so they need *dense or semi-dense* label patches
(digitised areas, an existing map such as ESA WorldCover / Dynamic World, or a benchmark like
LandCoverNet). Pixels labelled 0 are ignored in the loss, so partial labels work.
A GPU is strongly recommended; the demo also trains on CPU in a few minutes.'''),
("code", SETUP),
("code", r'''import torch
from torch.utils.data import DataLoader
from lulc import dl
torch.manual_seed(0); np.random.seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
D = cfg["dl"]; print("device:", DEVICE, "| config:", D)'''),
("md", "## 1. Data and spatial split"),
("code", r'''img1, prof, mask = C.load_reflectance(cfg, "image_t1")
stats = dict(np.load(C.out(cfg, "norm_stats.npz")))
x = io.normalize(img1, stats)                 # (C, H, W) in [0, 1]
lab, _, _ = io.read_raster(cfg["paths"]["dense_labels_t1"], dtype="uint8"); lab = lab[0]
lab[mask] = 0
H, W = lab.shape; P = D["patch"]

# Horizontal bands: train | val | test. Patch centres stay >= P/2 from the borders so no patch
# straddles two sets (prevents leakage).
rows = np.arange(H)[:, None] * np.ones((1, W))
def band(lo, hi):
    return (rows >= lo * H + P / 2) & (rows < hi * H - P / 2)
reg = {"train": band(0, .6), "val": band(.6, .8), "test": band(.8, 1)}
orig = {k: dl.patch_origins((H, W), P, D["stride"], lab, 0.05, region=v) for k, v in reg.items()}
print({k: len(v) for k, v in orig.items()}, "patches")

CLASS_VALUES = np.array(LABELS); K = len(CLASS_VALUES)
ds_tr = dl.SegPatchDataset(x, lab, orig["train"], P, CLASS_VALUES, augment=True)
ds_va = dl.SegPatchDataset(x, lab, orig["val"], P, CLASS_VALUES)
dl_tr = DataLoader(ds_tr, D["batch_size"], shuffle=True, num_workers=0, drop_last=True)
dl_va = DataLoader(ds_va, D["batch_size"], num_workers=0)'''),
("code", r'''xb, yb = next(iter(dl_tr))
cmap, norm = CMAP_NORM
fig, ax = plt.subplots(2, 4, figsize=(12, 6))
for i in range(4):
    ax[0, i].imshow(np.moveaxis(xb[i, cfg["rgb_bands"]].numpy(), 0, -1))
    yi = yb[i].numpy()
    yy = np.where(yi == dl.IGNORE, 0, CLASS_VALUES[np.clip(yi, 0, K - 1)])
    ax[1, i].imshow(yy, cmap=cmap, norm=norm, interpolation="nearest")
for a in ax.ravel(): a.axis("off")
plt.suptitle("Augmented training patches");'''),
("md", r'''## 2. Model and training
Loss = cross-entropy + Dice (handles class imbalance). AdamW, cosine LR schedule, early stopping on validation mIoU.'''),
("code", r'''# class weights ~ inverse sqrt frequency (optional)
freq = np.array([(lab == v).sum() for v in CLASS_VALUES], float)
w = torch.tensor((freq.sum() / freq) ** 0.5 / ((freq.sum() / freq) ** 0.5).mean(), dtype=torch.float32).to(DEVICE)

model = dl.build_seg_model(D["arch"], D["encoder"], x.shape[0], K, D["encoder_weights"])
model, hist = dl.train_model(model, dl_tr, dl_va, K, epochs=D["epochs"], lr=D["lr"], device=DEVICE,
                             loss_fn=dl.ComboLoss(K, w).to(DEVICE), patience=D["patience"],
                             save_path=C.out(cfg, f"{D['arch']}_{D['encoder']}.pt"))'''),
("code", r'''fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
hist.plot(x="epoch", y=["train_loss", "val_loss"], ax=ax[0], title="Loss")
hist.plot(x="epoch", y=["val_OA", "val_mIoU", "val_mF1"], ax=ax[1], title="Validation");'''),
("md", "## 3. Full-scene inference (overlapping tiles, blended) and test-region evaluation"),
("code", r'''prob = dl.predict_tiled(model, x, patch=max(P, 256), overlap=64, device=DEVICE)
dl_map = dl.probs_to_map(prob, CLASS_VALUES, mask)
io.write_raster(C.out(cfg, f"lulc_t1_{D['arch']}.tif"), dl_map, prof, "uint8", nodata=0, colormap=C.rasterio_colormap(cfg))

test = reg["test"] & (lab > 0)
rows_ = [{"model": D["arch"], **metrics.accuracy_report(lab[test], dl_map[test], LABELS, CN)["summary"]}]
best_ml = json.load(open(C.out(cfg, "ml_best.json")))["best_model"]
ml_path = C.out(cfg, f"lulc_t1_{best_ml}.tif")
if os.path.exists(ml_path):
    ml_map = io.read_raster(ml_path, dtype="uint8")[0][0]
    rows_.append({"model": best_ml + " (nb 02)", **metrics.accuracy_report(lab[test], ml_map[test], LABELS, CN)["summary"]})
print("Evaluation on the held-out test band (never seen by the CNN; note the ML model's sparse")
print("training polygons were drawn across the whole scene, so this slightly favours the ML map):")
pd.DataFrame(rows_).set_index("model").round(3)'''),
("code", r'''fig, ax = plt.subplots(1, 3 if os.path.exists(ml_path) else 2, figsize=(15, 5))
ax[0].imshow(io.to_rgb(img1, cfg["rgb_bands"])); ax[0].set_title("Image t1")
ax[1].imshow(dl_map, cmap=cmap, norm=norm, interpolation="nearest"); ax[1].set_title(D["arch"])
if os.path.exists(ml_path):
    ax[2].imshow(ml_map, cmap=cmap, norm=norm, interpolation="nearest"); ax[2].set_title(best_ml)
for a in ax: a.axhline(0.8 * H, color="w", ls="--"); a.axis("off")
plt.suptitle("Dashed line: start of test region");'''),
("md", r'''**Experiments worth running:** `arch: deeplabv3plus`, `encoder: efficientnet-b2`, larger patches,
adding the index bands as extra channels, or test-time augmentation (average predictions over flips).
For multi-temporal stacks of one year, stack dates as channels or see U-TAE (Garnot & Landrieu 2021).'''),
]

# ================================================================================== 04
NB["04_accuracy_assessment"] = [
("md", r'''# 04 · Accuracy assessment and area estimation
Implements the good-practice protocol of **Olofsson et al. (2014), *Remote Sensing of Environment* 148: 42-57**:

1. Design a **stratified random sample** using the map classes as strata.
2. Label the sample points from reference data (high-res imagery, field data) *independently of training*.
3. Estimate accuracy **and area with confidence intervals** with the stratified estimator.

Pixel-counting the map is biased by classification errors; error-adjusted areas correct for that.'''),
("code", SETUP),
("code", r'''MAP_FILE = None   # e.g. "outputs/lulc_t1_unet.tif"; None = best ML map of t1
best_ml = json.load(open(C.out(cfg, "ml_best.json")))["best_model"]
map_path = MAP_FILE or C.out(cfg, f"lulc_t1_{best_ml}.tif")
cmap_arr, prof, _ = io.read_raster(map_path, dtype="uint8"); cmap_arr = cmap_arr[0]
print("Assessing:", os.path.basename(map_path))'''),
("md", r'''## 1. Sample design
Total *n* from the target standard error of overall accuracy and the anticipated user's accuracies
(Olofsson eq. 13); rare classes get a minimum allocation (here 50).'''),
("code", r'''expected_ua = [0.90, 0.85, 0.80, 0.75, 0.70][:len(LABELS)]   # your prior guesses per class
n_total, alloc = metrics.stratified_sample_sizes(cmap_arr, LABELS, expected_ua, target_se_oa=0.01, min_per_class=50)
print("suggested total n:", n_total)
alloc.rename(index=CN).to_frame()'''),
("code", r'''rr, cc, mm = metrics.stratified_random_points(cmap_arr, alloc, seed=42)
import geopandas as gpd
from rasterio.transform import xy
xs, ys = xy(prof["transform"], rr, cc)
pts = gpd.GeoDataFrame({"map_class": mm, "ref_class": 0, "row": rr, "col": cc},
                       geometry=gpd.points_from_xy(xs, ys), crs=prof["crs"])
pts_path = C.out(cfg, "validation_points.gpkg")
pts.to_file(pts_path)
print(f"{len(pts)} points written to {pts_path}")'''),
("md", r'''## 2. Reference labelling
**Real projects:** open `validation_points.gpkg` in QGIS (or Google Earth Engine / Collect Earth),
interpret each point *blind to `map_class`* and fill `ref_class`; then set `REF_FILE` below.
The demo fills `ref_class` from the synthetic truth.'''),
("code", r'''REF_FILE = None   # e.g. "outputs/validation_points_labelled.gpkg"
if REF_FILE:
    pts = gpd.read_file(REF_FILE); pts = pts[pts.ref_class > 0]
elif cfg["use_demo_data"]:
    truth = io.read_raster(cfg["paths"]["dense_labels_t1"], dtype="uint8")[0][0]
    pts["ref_class"] = truth[pts.row, pts.col]
else:
    raise SystemExit("Label validation_points.gpkg and set REF_FILE")'''),
("md", "## 3. Accuracy (sample counts) and error-adjusted area"),
("code", r'''rep = metrics.accuracy_report(pts.ref_class.values, pts.map_class.values, LABELS, CN)
print("Unweighted sample statistics (NOT area-weighted):", {k: round(v, 3) for k, v in rep["summary"].items()})
metrics.plot_confusion_matrix(rep["confusion_matrix"], normalize=False, title="Sample counts");'''),
("code", r'''ol = metrics.olofsson_area_estimate(pts.map_class.values, pts.ref_class.values, cmap_arr, LABELS,
                                    cfg["pixel_area_ha"], CN)
print(f"Overall accuracy (area-weighted): {ol['OA']:.3f} ± {ol['OA_CI']:.3f} (95% CI)")
ol["table"].round(3)'''),
("code", r'''t = ol["table"]; xpos = np.arange(len(t))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(xpos - 0.2, t.mapped_area_ha, 0.4, label="Mapped (pixel count)", color="lightgray")
ax.bar(xpos + 0.2, t.adjusted_area_ha, 0.4, yerr=t.area_CI_ha, capsize=4, label="Error-adjusted ± 95% CI",
       color=[cfg["class_colors"][c] for c in LABELS])
if cfg["use_demo_data"]:
    ax.scatter(xpos + 0.2, [(truth == c).sum() * cfg["pixel_area_ha"] for c in LABELS], marker="*",
               s=120, color="k", zorder=5, label="True area (demo)")
ax.set_xticks(xpos, t.index); ax.set_ylabel("hectares"); ax.legend();'''),
("md", r'''Report OA, UA, PA **with confidence intervals** and the error-adjusted areas. Apply the same
protocol to change maps (strata = change/no-change or from-to classes; see notebook 05).'''),
]

# ================================================================================== 05
NB["05_change_detection_classical"] = [
("md", r'''# 05 · Change detection: post-classification and spectral methods
* **Post-classification comparison (PCC)** – compare two LULC maps → from-to transitions.
  Interpretable, but errors of both maps compound (accuracy ≈ OA₁ × OA₂ for change).
* **Change Vector Analysis (CVA)** – magnitude/direction of the spectral change vector (Malila 1980).
* **Index differencing** – e.g. ΔNDVI.
* **PCA + k-means** – unsupervised (Celik 2009).
* **Hybrid** – detect *where* change happened spectrally, then label *what* changed from the maps.
  Usually the most reliable classical option.'''),
("code", SETUP),
("code", r'''best_ml = json.load(open(C.out(cfg, "ml_best.json")))["best_model"]
m1, prof, _ = io.read_raster(C.out(cfg, f"lulc_t1_{best_ml}.tif"), dtype="uint8"); m1 = m1[0]
m2 = io.read_raster(C.out(cfg, f"lulc_t2_{best_ml}.tif"), dtype="uint8")[0][0]
img1, _, mask1 = C.load_reflectance(cfg, "image_t1")
img2, _, mask2 = C.load_reflectance(cfg, "image_t2")
nodata = mask1 | mask2 | (m1 == 0) | (m2 == 0)
stats = dict(np.load(C.out(cfg, "norm_stats.npz")))
x1, x2 = io.normalize(img1, stats), io.normalize(img2, stats)
truth_change = None
if cfg["paths"].get("change_labels") and os.path.exists(cfg["paths"]["change_labels"]):
    truth_change = io.read_raster(cfg["paths"]["change_labels"], dtype="uint8")[0][0]'''),
("md", "## 1. Post-classification comparison"),
("code", r'''tm = change.transition_matrix(m1, m2, LABELS, CN, cfg["pixel_area_ha"])
summ = change.change_summary(tm)
import seaborn as sns
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.heatmap(tm, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax[0], cbar=False); ax[0].set_title("Transition matrix (ha)")
summ[["gain", "loss"]].assign(loss=-summ["loss"]).plot.barh(ax=ax[1], color=["tab:green", "tab:red"])
ax[1].scatter(summ["net_change"], range(len(summ)), color="k", zorder=3, label="net"); ax[1].legend()
ax[1].set_title("Gains / losses (ha)"); plt.tight_layout()
summ.round(1)'''),
("code", r'''ft = change.from_to_map(m1, m2)
io.write_raster(C.out(cfg, "from_to_pcc.tif"), ft, prof, "uint16", nodata=0)
top = tm.stack(); top = top[[a != b for a, b in top.index]].sort_values(ascending=False).head(4)
print("Largest transitions (ha):"); print(top.round(1).to_string())
fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(io.to_rgb(img2, cfg["rgb_bands"]), alpha=0.5)
inv = {v: k for k, v in CN.items()}
for (a, b), col in zip(top.index, ["red", "orange", "magenta", "cyan"]):
    code = inv[a] * 100 + inv[b]
    ax.imshow(np.ma.masked_where(ft != code, np.ones_like(ft)), cmap=plt.matplotlib.colors.ListedColormap([col]),
              interpolation="nearest")
    ax.plot([], [], "s", color=col, label=f"{a} → {b}")
ax.legend(loc="lower right", fontsize=8); ax.axis("off"); ax.set_title("Main from-to changes (PCC)");'''),
("md", "## 2. Spectral change detection"),
("code", r'''mag, direc = change.cva(x1, x2)
cva_mask, t_cva = change.threshold_change(mag, "otsu", mask=nodata)
b = cfg["band_map"]
dndvi = change.index_difference(*(indices.compute_indices(im, b, ["NDVI"])[0] for im in (img1, img2)))
ndvi_mask, t_ndvi = change.threshold_change(np.abs(dndvi), "otsu", mask=nodata)
pk_mask = change.pca_kmeans_change(x1, x2, block=5)
hybrid = cva_mask & (m1 != m2)                       # spectral "where" + map "what"
results = {"PCC": (m1 != m2) & ~nodata, "CVA (Otsu)": cva_mask, "|ΔNDVI| (Otsu)": ndvi_mask,
           "PCA-kmeans": pk_mask, "Hybrid CVA+PCC": hybrid}
print(f"CVA threshold {t_cva:.3f} | ΔNDVI threshold {t_ndvi:.3f}")

fig, ax = plt.subplots(1, 6, figsize=(20, 4))
ax[0].imshow(mag, cmap="inferno"); ax[0].set_title("CVA magnitude")
for a, (k, v) in zip(ax[1:], results.items()):
    a.imshow(v, cmap="gray"); a.set_title(k)
for a in ax: a.axis("off")'''),
("code", r'''for k, v in results.items():
    io.write_raster(C.out(cfg, f"change_{k.split()[0].lower().replace('|','').replace('δ','d')}.tif"),
                    v.astype("uint8"), prof, "uint8")
if truth_change is not None:
    valid = (truth_change > 0) & ~nodata
    comp = pd.DataFrame({k: change.change_detection_metrics(truth_change[valid] == 2, v[valid])
                         for k, v in results.items()}).T
    display(comp.round(3))
    print("Note how PCC over-detects change (low precision): map errors at t1 and t2 compound.")'''),
("code", r'''# Semantic change restricted to the hybrid mask
ft_h = np.where(hybrid, ft, 0).astype("uint16")
io.write_raster(C.out(cfg, "from_to_hybrid.tif"), ft_h, prof, "uint16", nodata=0)
m2_h = np.where(hybrid, m2, m1)          # outside detected change, keep the t1 label
tm_h = change.transition_matrix(m1, m2_h, LABELS, CN, cfg["pixel_area_ha"])
change.change_summary(tm_h).round(1)'''),
("md", r'''For unbiased **change-area estimates**, sample the change map stratified by change classes and
use notebook 04's `olofsson_area_estimate` with the change map as strata. → Deep-learning change detection in **06**.'''),
]

# ================================================================================== 06
NB["06_change_detection_dl"] = [
("md", r'''# 06 · Deep-learning bitemporal change detection
Two established architectures (Daudt, Le Saux & Boulch 2018, *ICIP*), here with pretrained encoders:

* **Early fusion (FC-EF):** both dates stacked as channels → U-Net.
* **Siamese difference (FC-Siam-diff):** a *shared* encoder per date; |feature difference| → decoder.

Needs binary change labels (1 = no change, 2 = change, 0 = unlabelled). Public benchmarks for
pre-training/validation: **OSCD** (Sentinel-2), LEVIR-CD, SECOND (semantic change).'''),
("code", SETUP),
("code", r'''import torch
from torch.utils.data import DataLoader
from lulc import dl
torch.manual_seed(0); np.random.seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
D = cfg["dl"]; print("device:", DEVICE)

img1, prof, mask1 = C.load_reflectance(cfg, "image_t1")
img2, _, mask2 = C.load_reflectance(cfg, "image_t2")
stats = dict(np.load(C.out(cfg, "norm_stats.npz")))
x1, x2 = io.normalize(img1, stats), io.normalize(img2, stats)
chg = io.read_raster(cfg["paths"]["change_labels"], dtype="uint8")[0][0]
chg[mask1 | mask2] = 0
H, W = chg.shape; P = D["patch"]
print("change fraction:", round(float((chg == 2).sum() / (chg > 0).sum()), 3))'''),
("code", r'''rows = np.arange(H)[:, None] * np.ones((1, W))
def band(lo, hi):
    return (rows >= lo * H + P / 2) & (rows < hi * H - P / 2)
reg = {"train": band(0, .6), "val": band(.6, .8), "test": band(.8, 1)}
orig = {k: dl.patch_origins((H, W), P, D["stride"], chg, 0.05, region=v) for k, v in reg.items()}
print({k: len(v) for k, v in orig.items()}, "patches")
ds_tr = dl.ChangePatchDataset(x1, x2, chg, orig["train"], P, augment=True)
ds_va = dl.ChangePatchDataset(x1, x2, chg, orig["val"], P)
dl_tr = DataLoader(ds_tr, D["batch_size"], shuffle=True, drop_last=True)
dl_va = DataLoader(ds_va, D["batch_size"])'''),
("md", "## Train (change is rare → weighted CE + Dice, early stopping on change-class F1)"),
("code", r'''p_change = (chg == 2).sum() / (chg > 0).sum()
w = torch.tensor([1.0, min(10.0, (1 - p_change) / p_change) ** 0.5], dtype=torch.float32).to(DEVICE)
model = dl.build_cd_model(D["cd_model"], D["encoder"], x1.shape[0], D["encoder_weights"])
model, hist = dl.train_model(model, dl_tr, dl_va, 2, epochs=D["epochs"], lr=D["lr"], device=DEVICE,
                             loss_fn=dl.ComboLoss(2, w).to(DEVICE), bitemporal=True, monitor="F1_change",
                             patience=D["patience"], save_path=C.out(cfg, f"cd_{D['cd_model']}.pt"))
hist.plot(x="epoch", y=["train_loss", "val_loss", "val_F1_change"], figsize=(7, 3.5));'''),
("code", r'''prob = dl.predict_tiled(model, (x1, x2), patch=max(P, 256), overlap=64, device=DEVICE)
p_chg = prob[1]
io.write_raster(C.out(cfg, f"change_prob_{D['cd_model']}.tif"), p_chg, prof, "float32")
# pick the probability threshold on the VALIDATION region, then apply it to test
val = reg["val"] & (chg > 0)
ths = np.linspace(0.1, 0.9, 17)
f1s = [change.change_detection_metrics(chg[val] == 2, p_chg[val] > t)["F1"] for t in ths]
t_best = ths[int(np.argmax(f1s))]; print("threshold (val):", t_best)
dl_change = (p_chg > t_best) & ~(mask1 | mask2)
io.write_raster(C.out(cfg, f"change_{D['cd_model']}.tif"), dl_change.astype("uint8"), prof, "uint8")'''),
("code", r'''test = reg["test"] & (chg > 0)
rows_ = {D["cd_model"]: change.change_detection_metrics(chg[test] == 2, dl_change[test])}
for k in ("cva", "hybrid", "pcc"):          # classical results from notebook 05
    f = C.out(cfg, f"change_{k}.tif")
    if os.path.exists(f):
        m = io.read_raster(f, dtype="uint8")[0][0].astype(bool)
        rows_[k.upper() + " (nb 05)"] = change.change_detection_metrics(chg[test] == 2, m[test])
print("Held-out test region:")
pd.DataFrame(rows_).T.round(3)'''),
("code", r'''fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
ax[0].imshow(io.to_rgb(img1, cfg["rgb_bands"])); ax[0].set_title("t1")
ax[1].imshow(io.to_rgb(img2, cfg["rgb_bands"])); ax[1].set_title("t2")
ax[2].imshow(p_chg, cmap="inferno", vmin=0, vmax=1); ax[2].set_title("P(change)")
ax[3].imshow(chg == 2, cmap="Greys"); ax[3].contour(dl_change, [0.5], colors="r", linewidths=0.6)
ax[3].set_title("Reference (black) vs predicted (red)")
for a in ax: a.axhline(0.8 * H, color="c", ls="--"); a.axis("off")'''),
("md", r'''**Semantic change ("from → to")**: combine this binary mask with the LULC maps from notebooks
02/03, exactly like the hybrid approach in notebook 05:
```python
from_to = np.where(dl_change, change.from_to_map(map_t1, map_t2), 0)
```
Alternatives to explore: `cd_model: early_fusion`, transformer models such as BIT (Chen et al. 2021)
or ChangeFormer (Bandara & Patel 2022) via [`torchgeo`](https://github.com/microsoft/torchgeo).'''),
]

for name, cells in NB.items():
    nbf.write(nb(cells), f"notebooks/{name}.ipynb")
    print("wrote", name)
