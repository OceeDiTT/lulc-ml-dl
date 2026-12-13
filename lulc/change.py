"""Change detection: post-classification comparison and unsupervised spectral methods."""
from __future__ import annotations

import numpy as np
import pandas as pd


def transition_matrix(map_t1, map_t2, labels, class_names=None, pixel_area_ha=0.01, nodata=0):
    """From-to matrix in hectares (rows = t1 class, cols = t2 class)."""
    valid = (map_t1 != nodata) & (map_t2 != nodata)
    k = len(labels)
    lut = {l: i for i, l in enumerate(labels)}
    a = np.vectorize(lut.get)(map_t1[valid]); b = np.vectorize(lut.get)(map_t2[valid])
    m = np.bincount(a * k + b, minlength=k * k).reshape(k, k) * pixel_area_ha
    names = [class_names.get(int(l), str(l)) if class_names else str(l) for l in labels]
    df = pd.DataFrame(m, index=names, columns=names)
    df.index.name, df.columns.name = "from (t1)", "to (t2)"
    return df


def change_summary(tm):
    """Gains, losses, net change and persistence per class from a transition matrix (ha)."""
    m = tm.values
    out = pd.DataFrame({"area_t1": m.sum(1), "area_t2": m.sum(0), "persistence": np.diag(m),
                        "loss": m.sum(1) - np.diag(m), "gain": m.sum(0) - np.diag(m)}, index=tm.index)
    out["net_change"] = out["gain"] - out["loss"]
    out["net_change_%"] = 100 * out["net_change"] / out["area_t1"].replace(0, np.nan)
    return out


def from_to_map(map_t1, map_t2, nodata=0):
    """Encode each pixel as from*100 + to (e.g. 302 = class 3 -> class 2); unchanged -> 0."""
    code = map_t1.astype("uint16") * 100 + map_t2.astype("uint16")
    code[(map_t1 == map_t2) | (map_t1 == nodata) | (map_t2 == nodata)] = 0
    return code


def cva(img_t1, img_t2):
    """Change Vector Analysis: magnitude (Euclidean norm of the difference vector) and
    direction (angle between the two spectra, radians). Inputs must be radiometrically
    comparable (same normalisation / surface reflectance)."""
    d = img_t2 - img_t1
    mag = np.sqrt((d ** 2).sum(0))
    dot = (img_t1 * img_t2).sum(0)
    norm = np.linalg.norm(img_t1, axis=0) * np.linalg.norm(img_t2, axis=0) + 1e-9
    direction = np.arccos(np.clip(dot / norm, -1, 1))
    return mag, direction


def index_difference(idx_t1, idx_t2):
    """Simple image differencing (e.g. dNDVI, dNBR)."""
    return idx_t2 - idx_t1


def threshold_change(magnitude, method="otsu", k=2.0, mask=None):
    """Binary change mask from a change-magnitude image: 'otsu' or 'std' (mean + k*std)."""
    v = magnitude[~mask] if mask is not None else magnitude.ravel()
    v = v[np.isfinite(v)]
    if method == "otsu":
        from skimage.filters import threshold_otsu
        t = threshold_otsu(v)
    elif method == "std":
        t = v.mean() + k * v.std()
    else:
        raise ValueError(method)
    return magnitude > t, float(t)


def pca_kmeans_change(img_t1, img_t2, block=5, n_components=3, seed=0, sample=100_000):
    """Unsupervised change detection after Celik (2009, IEEE GRSL): PCA on non-overlapping
    difference-image blocks, then k-means (k=2) on per-pixel neighbourhood feature vectors.
    Works on a single-band difference (mean abs difference across bands)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from numpy.lib.stride_tricks import sliding_window_view
    diff = np.abs(img_t2 - img_t1).mean(0)
    h, w = diff.shape
    pad = block // 2
    padded = np.pad(diff, pad, mode="reflect")
    win = sliding_window_view(padded, (block, block)).reshape(h * w, block * block)
    rng = np.random.default_rng(seed)
    pca = PCA(n_components).fit(win[rng.choice(h * w, min(sample, h * w), replace=False)])
    feats = pca.transform(win)
    km = KMeans(2, n_init=10, random_state=seed).fit(feats[rng.choice(h * w, min(sample, h * w), replace=False)])
    lab = km.predict(feats).reshape(h, w)
    changed_cluster = np.argmax([diff[lab == c].mean() for c in (0, 1)])
    return lab == changed_cluster


def change_detection_metrics(y_true, y_pred):
    """Binary change metrics (precision, recall, F1, IoU, OA, kappa) on boolean arrays."""
    t, p = y_true.ravel().astype(bool), y_pred.ravel().astype(bool)
    tp = (t & p).sum(); fp = (~t & p).sum(); fn = (t & ~p).sum(); tn = (~t & ~p).sum()
    n = tp + fp + fn + tn
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return {"precision": prec, "recall": rec, "F1": 2 * prec * rec / max(prec + rec, 1e-12),
            "IoU": tp / max(tp + fp + fn, 1), "OA": oa, "kappa": (oa - pe) / (1 - pe + 1e-12)}
