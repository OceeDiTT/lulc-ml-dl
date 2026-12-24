# LULC Classification & Change Detection Toolkit

A notebook-driven toolkit for land-use / land-cover (LULC) mapping and change detection from
multispectral satellite imagery (Sentinel-2, Landsat 8/9 or any multiband GeoTIFF). It combines
widely used machine-learning and deep-learning models with accuracy-assessment practices that
produce results you can report with confidence.

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [Methods included](#2-methods-included)
3. [Project structure](#3-project-structure)
4. [Installation](#4-installation)
5. [Quick start with the demo data](#5-quick-start-with-the-demo-data)
6. [The notebooks](#6-the-notebooks)
7. [Using your own data](#7-using-your-own-data)
8. [Configuration reference](#8-configuration-reference)
9. [Outputs](#9-outputs)
10. [Python package reference](#10-python-package-reference)
11. [Methodological principles](#11-methodological-principles)
12. [Extending the toolkit](#12-extending-the-toolkit)
13. [References](#13-references)

---

## 1. What the project does

The toolkit covers the full workflow from raw image stacks to defensible land-cover and change statistics:

```
 Imagery (2 dates) + training polygons
        │
        ▼
 01 Data preparation ──► features, normalisation, spatially blocked train/test split
        │
        ├──► 02 Machine-learning classification ─┐
        │                                        ├──► LULC maps (date 1, date 2)
        └──► 03 Deep-learning segmentation ──────┘            │
                                                              ▼
                              04 Accuracy assessment & error-adjusted area estimates
                                                              │
                                                              ▼
                       05 Classical change detection   06 Deep-learning change detection
                       (post-classification, CVA, …)   (Siamese / early-fusion U-Nets)
```

Everything runs out of the box on a built-in **synthetic two-date scene with known truth**, so you
can see each step working before you bring your own data.

## 2. Methods included

| Task | Method | Where |
|---|---|---|
| Pixel classification | Random Forest, SVM (RBF), XGBoost, LightGBM, k-NN | notebook 02, `lulc/ml.py` |
| Semantic segmentation | U-Net, U-Net++, DeepLabV3+, FPN, PSPNet with pretrained encoders (ResNet, EfficientNet, …) | notebook 03, `lulc/dl.py` |
| Accuracy assessment | Confusion matrix, OA, kappa, producer's/user's accuracy, F1, IoU; stratified sampling design; error-adjusted area with 95 % CIs (Olofsson et al. 2014) | notebook 04, `lulc/metrics.py` |
| Change detection (classical) | Post-classification comparison with transition matrices; Change Vector Analysis; index differencing (ΔNDVI); PCA + k-means; hybrid CVA + map labels | notebook 05, `lulc/change.py` |
| Change detection (deep learning) | Siamese-difference U-Net (FC-Siam-diff style), early-fusion U-Net (FC-EF style) | notebook 06, `lulc/dl.py` |
| Spectral indices | NDVI, NDWI, MNDWI, NDBI, NBR, SAVI, EVI, BSI | `lulc/indices.py` |

## 3. Project structure

```
rs_lulc/
├── config.yaml                   All settings: paths, bands, classes, model parameters
├── environment.yml               Conda environment
├── requirements.txt              pip requirements
├── pytest.ini
├── lulc/                         Reusable Python package
│   ├── config.py                 Loads config.yaml, plotting helpers
│   ├── io.py                     Raster read/write, band stacking, normalisation, RGB display
│   ├── indices.py                Spectral indices
│   ├── sampling.py               Rasterise training vectors, extract pixels, spatial splits
│   ├── ml.py                     Classical classifiers, tuning, tiled prediction
│   ├── dl.py                     Datasets, segmentation & change models, training, tiled inference
│   ├── metrics.py                Accuracy metrics, sample design, area estimation
│   ├── change.py                 Transition matrices, CVA, thresholding, change metrics
│   └── synthetic.py              Synthetic bitemporal scene for the demo
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_ml_classification.ipynb
│   ├── 03_dl_segmentation.ipynb
│   ├── 04_accuracy_assessment.ipynb
│   ├── 05_change_detection_classical.ipynb
│   └── 06_change_detection_dl.ipynb
├── tests/test_core.py            Automated checks for the core (non-deep-learning) code
├── data/                         Your input data (the demo scene is created in data/demo/)
└── outputs/                      Everything the notebooks produce
```

## 4. Installation

**Requirements:** Python 3.10 or newer, and about 2 GB of disk space (more for a GPU build of PyTorch).

With conda (recommended, because `rasterio` and `geopandas` depend on compiled geospatial libraries):

```bash
conda env create -f environment.yml
conda activate lulc
```

With pip:

```bash
pip install -r requirements.txt
```

**GPU (optional).** Notebooks 03 and 06 train neural networks. They run on a CPU, but a CUDA GPU is much
faster. To use one, install the matching PyTorch build from <https://pytorch.org/get-started/locally/>.
Notebooks 01, 02, 04 and 05 do not use PyTorch.

Verify the installation:

```bash
pytest -q
```

## 5. Quick start with the demo data

1. Start Jupyter from the project folder:
   ```bash
   jupyter lab
   ```
2. Open the `notebooks/` folder and run the notebooks **in numerical order** (Run → Run All Cells).
   The first run of notebook 01 generates the synthetic scene automatically in `data/demo/`.
3. Inspect the results in `outputs/`.

Each notebook reads files written by the previous ones, so keep the order 01 → 02 → 03 → 04 → 05 → 06.
Notebooks 04 and 05 use the machine-learning maps from notebook 02, so the classical path is
01 → 02 → 04 → 05. Notebooks 03 and 06 are the deep-learning notebooks.

The demo scene is 512 × 512 pixels with six bands (blue, green, red, NIR, SWIR1, SWIR2) at two dates and five classes
(Water, Forest, Cropland, Built-up, Bare soil). Between the two dates, parts of the forest become cropland and parts of
cropland and bare soil become built-up. The true classes and true change map are known, so the notebooks can show
how close each method gets.

## 6. The notebooks

### 01 · Data preparation
Loads both images and checks they share one grid. Computes robust per-band normalisation statistics **from both dates
together**, adds spectral indices, rasterises the training polygons, plots class spectral signatures, and builds a
spatially blocked train/test split.
*Produces:* feature stacks, normalisation statistics, training/test sample tables.

### 02 · Machine-learning classification
Trains the models listed in `config.yaml`, compares them on the spatially independent test set (overall accuracy,
kappa, macro-F1, mIoU), tunes the best one with spatially grouped cross-validation, computes permutation feature
importance, and classifies both dates wall-to-wall with a confidence layer.
*Produces:* classified maps for date 1 and date 2, confidence rasters, saved models.

### 03 · Deep-learning segmentation
Cuts the scene into patches (with flip/rotation augmentation), trains a segmentation network, predicts the whole scene
with overlapping blended tiles, and evaluates on a held-out region next to the machine-learning map. Pixels with
label 0 are ignored in the loss, so partially labelled data works.
*Needs:* a label raster (`dense_labels_t1`). *Produces:* a classified map and trained weights.

### 04 · Accuracy assessment
Follows the Olofsson et al. (2014) protocol. Computes the required sample size, draws a stratified random sample using
the map classes as strata, and exports it as `validation_points.gpkg` for reference labelling in a GIS. Then reports
area-weighted overall, user's and producer's accuracy and **error-adjusted class areas with 95 % confidence intervals**.
*Produces:* validation points and an accuracy/area table.

### 05 · Change detection: classical methods
Compares the two classified maps (transition matrix in hectares, gains, losses, net change, from-to map) and
detects change directly from the imagery with CVA, ΔNDVI and PCA-kmeans. A hybrid method keeps only map changes that are
also supported by spectral change. If a change reference raster is available, all methods are scored side by side
(precision, recall, F1, IoU, kappa).
*Produces:* from-to maps and binary change masks.

### 06 · Change detection: deep learning
Trains a bitemporal network (Siamese-difference or early-fusion U-Net) on image pairs with binary change labels,
chooses the probability threshold on a validation region, evaluates on a held-out test region, and compares against
the classical results from notebook 05.
*Needs:* a change label raster (`change_labels`). *Produces:* change probability and change mask rasters.

## 7. Using your own data

### What you need

| Item | Requirements |
|---|---|
| **Two images** | Multiband GeoTIFFs of the same area on the **same grid** (same CRS, pixel size and extent). Surface reflectance, cloud-masked (set a nodata value), ideally from the same season. Band order must match `band_map` in `config.yaml`. |
| **Training data** | A polygon or point file (GeoPackage, Shapefile or GeoJSON) per date, with an integer class column (values 1 to 255; 0 means unlabelled). The file may be in any CRS; it is reprojected automatically. |
| **Label rasters** *(only for deep learning)* | A single-band raster on the same grid as the image: class codes 1..K, 0 = unlabelled. For change detection: 1 = no change, 2 = change, 0 = unlabelled. |

If each band is its own file (for example Sentinel-2 `.jp2` files at 10 m and 20 m), combine them first:

```python
from lulc import io
io.stack_bands(["B02.jp2", "B03.jp2", "B04.jp2", "B08.jp2", "B11.jp2", "B12.jp2"],
               out_path="data/s2_t1.tif", ref_index=0)   # 20 m bands are resampled to the 10 m grid
```

### Steps

1. Put your files in `data/`.
2. Edit `config.yaml`:
   - set `use_demo_data: false`;
   - set the four required `paths` (`image_t1`, `image_t2`, `training_t1`, `training_t2`) and, for deep learning, `dense_labels_t1` and `change_labels`;
   - set `band_map` to your band order and `reflectance_scale` / `reflectance_offset` (see the table below);
   - set `pixel_size_m`;
   - set `class_field` and describe your classes under `classes` (code → name and colour).
3. Run notebooks 01 → 02 → 04 → 05 (and 03 → 06 for deep learning).
4. In notebook 04, open `outputs/validation_points.gpkg` in QGIS, fill in `ref_class` for every point by interpreting
   independent reference imagery **without looking at `map_class`**, save the file, and set `REF_FILE` in the notebook to it.

### Converting pixel values to reflectance

The toolkit computes `reflectance = DN / reflectance_scale + reflectance_offset`.

| Data | `reflectance_scale` | `reflectance_offset` |
|---|---|---|
| Sentinel-2 L2A, processing baseline < 04.00 (before 25 Jan 2022) | 10000 | 0.0 |
| Sentinel-2 L2A, processing baseline ≥ 04.00 | 10000 | -0.1 |
| Landsat Collection 2 Level-2 surface reflectance | 36363.6 | -0.2 |
| Data already scaled 0–1 | 1 | 0.0 |

### How many training samples?

Aim for at least a few hundred pixels per class, drawn from many separate polygons spread across the area, and
include enough examples of every spectral variant of a class. Many small polygons in different places carry more
information than a few large ones.

## 8. Configuration reference

All behaviour is controlled from `config.yaml`; paths are relative to the project folder.

| Key | Meaning |
|---|---|
| `use_demo_data` | `true` generates and uses the synthetic scene; `false` uses your own files |
| `paths.image_t1`, `paths.image_t2` | The two multiband images |
| `paths.training_t1`, `paths.training_t2` | Training vector files for each date |
| `paths.dense_labels_t1` | Label raster for deep-learning segmentation (optional) |
| `paths.change_labels` | Change label raster (optional; used for scoring and for deep-learning change detection) |
| `paths.out_dir` | Folder for all results |
| `reflectance_scale`, `reflectance_offset` | DN → reflectance conversion |
| `pixel_size_m` | Pixel size in metres (used to convert pixel counts to hectares) |
| `band_map` | Zero-based index of each named band: `blue`, `green`, `red`, `nir`, `swir1`, `swir2` |
| `rgb_bands` | Band indices used for true-colour display |
| `indices` | Spectral indices to add as features: any of NDVI, NDWI, MNDWI, NDBI, NBR, SAVI, EVI, BSI |
| `class_field` | Name of the integer class column in the training files |
| `classes` | `code: [name, colour]` for each class |
| `ml.models` | Models to compare: `rf`, `svm`, `xgb`, `lgbm`, `knn` |
| `ml.max_samples_per_class` | Cap on training pixels per class (balances classes and speeds up training) |
| `ml.spatial_block_px` | Block size in pixels for the spatial split and grouped cross-validation |
| `ml.test_size` | Fraction of blocks held out for testing |
| `ml.tune`, `ml.tune_iter` | Whether to tune the best model, and the number of random search iterations |
| `dl.arch` | `unet`, `unetplusplus`, `deeplabv3plus`, `fpn` or `pspnet` |
| `dl.encoder` | Backbone, for example `resnet34`, `resnet50`, `efficientnet-b2` |
| `dl.encoder_weights` | `imagenet` for pretrained weights, or `null` to train from scratch |
| `dl.patch`, `dl.stride` | Training patch size (must be divisible by 32) and step between patches |
| `dl.batch_size`, `dl.epochs`, `dl.lr`, `dl.patience` | Training hyper-parameters; `patience` is the number of epochs without improvement before early stopping |
| `dl.cd_model` | Change network: `siam_diff` or `early_fusion` |

## 9. Outputs

All results are written to `outputs/`. Maps are GeoTIFFs that open directly in QGIS or ArcGIS with the georeferencing of the input.

| File | Description | Notebook |
|---|---|---|
| `features_t1.tif`, `features_t2.tif`, `feature_names.json` | Bands plus indices | 01 |
| `norm_stats.npz` | Normalisation statistics shared by both dates | 01 |
| `samples_t1.npz`, `samples_t2.npz` | Training pixels with train/test flags | 01 |
| `lulc_t1_<model>.tif`, `lulc_t2_<model>.tif` | Classified maps (colour table included) | 02 |
| `confidence_t*_<model>.tif` | Highest class probability per pixel | 02 |
| `model_t*_<model>.joblib`, `ml_best.json` | Saved models and the name of the best one | 02 |
| `lulc_t1_<arch>.tif`, `<arch>_<encoder>.pt` | Deep-learning map and trained weights | 03 |
| `validation_points.gpkg` | Stratified random validation sample | 04 |
| `from_to_pcc.tif`, `from_to_hybrid.tif` | From-to maps; the value is `from × 100 + to` (for example `302` = class 3 → class 2), 0 = no change | 05 |
| `change_pcc.tif`, `change_cva.tif`, `change_dndvi.tif`, `change_pca-kmeans.tif`, `change_hybrid.tif` | Binary change masks | 05 |
| `change_prob_<model>.tif`, `change_<model>.tif`, `cd_<model>.pt` | Deep-learning change probability, mask and weights | 06 |

## 10. Python package reference

The notebooks are thin; all logic is in the `lulc` package, which you can also import in your own scripts.

| Module | Main functions |
|---|---|
| `lulc.io` | `read_raster`, `write_raster`, `stack_bands`, `percentile_stats`, `normalize`, `to_rgb`, `block_windows` |
| `lulc.indices` | `compute_indices`, `add_indices` |
| `lulc.sampling` | `rasterize_labels`, `extract_samples`, `spatial_split`, `spatial_blocks`, `class_counts` |
| `lulc.ml` | `get_model`, `tune_model`, `predict_image`, `feature_importance` |
| `lulc.dl` | `SegPatchDataset`, `ChangePatchDataset`, `build_seg_model`, `build_cd_model`, `ComboLoss`, `train_model`, `predict_tiled`, `probs_to_map` |
| `lulc.metrics` | `accuracy_report`, `plot_confusion_matrix`, `stratified_sample_sizes`, `stratified_random_points`, `olofsson_area_estimate` |
| `lulc.change` | `transition_matrix`, `change_summary`, `from_to_map`, `cva`, `index_difference`, `threshold_change`, `pca_kmeans_change`, `change_detection_metrics` |

Minimal scripted example:

```python
from lulc import config as C, io, indices, sampling, ml

cfg = C.load_config("config.yaml")
img, prof, nodata = C.load_reflectance(cfg, "image_t1")
feat, names = indices.add_indices(img, cfg["band_map"], cfg["indices"])

labels = sampling.rasterize_labels(cfg["paths"]["training_t1"], prof, cfg["class_field"])
X, y, rows, cols = sampling.extract_samples(feat, labels, nodata)
train, test = sampling.spatial_split(rows, cols, y, block_size=64)

model = ml.get_model("rf").fit(X[train], y[train])
class_map = ml.predict_image(model, feat, nodata)
io.write_raster("lulc_map.tif", class_map, prof, dtype="uint8", nodata=0)
```

## 11. Methodological principles

- Neighbouring pixels are almost identical, so a random pixel split puts near-copies of
  training pixels into the test set and inflates accuracy. Whole spatial blocks are assigned to either training or
  testing, and the same blocks define the folds used for tuning.

- Statistics are computed on both images together and reused, so differences between
  dates reflect real change rather than rescaling.

- Counting mapped pixels gives biased area estimates because classification errors do not cancel out.
  Notebook 04 corrects the areas and gives confidence intervals.

- A pixel is flagged as changed if either map is wrong, so false change is
  common. The hybrid method in notebook 05 and the bitemporal networks in notebook 06 are designed to reduce this.

- Overall accuracy, per-class user's and producer's accuracy, F1 and IoU are all provided.

```