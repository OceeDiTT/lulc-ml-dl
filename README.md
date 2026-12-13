# LULC classification & change detection toolkit

A notebook-driven workflow for land-use/land-cover (LULC) mapping and change detection from
multispectral imagery (Sentinel-2, Landsat 8/9), built on well-established ML and DL methods
and on accuracy-assessment good practice.

```
rs_lulc/
├── config.yaml                 ← all paths, classes, bands and model settings
├── lulc/                       ← reusable Python package
│   ├── io.py                   raster read/write, band stacking, normalisation, RGB display
│   ├── indices.py              NDVI, NDWI, MNDWI, NDBI, NBR, SAVI, EVI, BSI
│   ├── sampling.py             rasterise training polygons, pixel extraction, spatially blocked splits
│   ├── ml.py                   RF, SVM, XGBoost, LightGBM, k-NN; tuning with spatial group CV; tiled prediction
│   ├── dl.py                   U-Net/U-Net++/DeepLabV3+/FPN/PSPNet; Siamese & early-fusion change nets; training; tiled inference
│   ├── metrics.py              OA, kappa, PA/UA, F1, IoU; Olofsson et al. (2014) area estimation & sample design
│   ├── change.py               transition matrices, gains/losses, from-to maps, CVA, ΔNDVI, PCA-kmeans
│   ├── config.py               config loader & plotting helpers
│   └── synthetic.py            synthetic bitemporal scene so everything runs out of the box
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_ml_classification.ipynb
│   ├── 03_dl_segmentation.ipynb
│   ├── 04_accuracy_assessment.ipynb
│   ├── 05_change_detection_classical.ipynb
│   └── 06_change_detection_dl.ipynb
├── tests/test_core.py
└── build_notebooks.py          regenerates the notebooks from one source file
```

## Quick start
```bash
conda env create -f environment.yml && conda activate lulc     # or: pip install -r requirements.txt
pytest -q                                                       # optional sanity check
jupyter lab                                                     # run notebooks 01 → 06 in order
```
With `use_demo_data: true` the first notebook generates a synthetic 512×512, 6-band, 5-class
scene for two dates (with known truth) so you can see every step working before using your data.
Notebooks 03 and 06 need PyTorch; a GPU is recommended but not required for the demo.

## Workflow
| Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|
| 01 | Load & check both dates, shared normalisation, indices, rasterise polygons, spectral signatures, spatial train/test split | `features_t*.tif`, `samples_t*.npz`, `norm_stats.npz` |
| 02 | Train/compare RF, SVM, XGBoost, LightGBM, k-NN; tune best model; permutation importance; maps + confidence for both dates | `lulc_t*_<model>.tif`, `confidence_*.tif`, `model_*.joblib` |
| 03 | CNN semantic segmentation (default U-Net/ResNet-34), patch datasets with augmentation, CE+Dice loss, early stopping, blended tiled inference, comparison with ML map | `lulc_t1_<arch>.tif`, weights `.pt` |
| 04 | Stratified random sample design, export points for reference labelling in QGIS, error-adjusted areas with 95 % CIs | `validation_points.gpkg` |
| 05 | Post-classification comparison (transition matrix, gains/losses, from-to map), CVA, ΔNDVI, PCA-kmeans, hybrid CVA+PCC | `from_to_*.tif`, `change_*.tif` |
| 06 | Siamese-difference / early-fusion U-Net change detection, threshold chosen on validation, comparison with classical methods | `change_prob_*.tif`, `change_<model>.tif` |

## Using your own data
1. **Imagery**: two co-registered multiband GeoTIFFs on the same grid, cloud-masked (nodata set),
   ideally same season. Band order must match `band_map` in `config.yaml`. Separate band files can be
   stacked with `io.stack_bands`.
2. **Scaling**: set `reflectance_scale` / `reflectance_offset`.
   Sentinel-2 L2A: scale 10000, offset −0.1 for processing baseline ≥ 04.00 (acquisitions from 25 Jan 2022),
   otherwise 0. Landsat Collection 2 L2 SR: reflectance = DN × 0.0000275 − 0.2, i.e. `reflectance_scale: 36363.6`, `reflectance_offset: -0.2`.
3. **Training data**: polygons/points with an integer `class_id` (codes 1..255; 0 = unlabelled).
   Edit `classes` in `config.yaml` (names and colours).
4. **Deep learning** needs dense or semi-dense label rasters (`dense_labels_t1`, `change_labels`);
   unlabelled pixels (0) are ignored by the loss.
5. Set `use_demo_data: false`. In notebook 04 label the exported points and set `REF_FILE`.

## Methodological choices worth keeping
* **Spatially blocked validation** everywhere: random pixel splits overestimate accuracy because of spatial autocorrelation.
* **One normalisation for both dates**, so spectral change is real change and not a scaling artefact.
* **Report area-weighted accuracy and error-adjusted areas with CIs** (Olofsson et al. 2014), not just kappa
  (Pontius & Millones 2011 explain why kappa is a weak summary).
* **Post-classification comparison compounds errors** of both maps; the hybrid (spectral mask + map labels) and
  bitemporal DL models usually give far fewer false changes.

## Key references
Belgiu & Drăguţ (2016) Random forest in remote sensing, *ISPRS J.* 114 · Mountrakis et al. (2011) SVMs in RS, *ISPRS J.* 66 ·
Ronneberger et al. (2015) U-Net · Chen et al. (2018) DeepLabV3+ · Daudt, Le Saux & Boulch (2018) Fully convolutional siamese
networks for change detection, *ICIP* · Olofsson et al. (2014) Good practices for estimating area and assessing accuracy of land change,
*RSE* 148 · Malila (1980) Change vector analysis · Celik (2009) PCA and k-means change detection, *IEEE GRSL* 6 ·
Ploton et al. (2020) Spatial validation reveals poor predictive performance, *Nat. Commun.* 11.
# lulc-ml-dl
