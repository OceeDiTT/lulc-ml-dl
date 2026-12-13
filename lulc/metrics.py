"""Accuracy assessment: confusion matrix statistics and Olofsson et al. (2014) area estimation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score


def accuracy_report(y_true, y_pred, labels=None, class_names=None):
    """Confusion matrix (rows = reference, cols = map) with OA, kappa, PA/UA/F1 and IoU per class."""
    labels = np.unique(np.concatenate([y_true, y_pred])) if labels is None else np.asarray(labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    names = [class_names.get(int(l), str(l)) if class_names else str(l) for l in labels]
    tp = np.diag(cm).astype(float)
    pa = tp / np.maximum(cm.sum(1), 1)          # producer's accuracy = recall
    ua = tp / np.maximum(cm.sum(0), 1)          # user's accuracy = precision
    f1 = 2 * pa * ua / np.maximum(pa + ua, 1e-12)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    per_class = pd.DataFrame({"PA (recall)": pa, "UA (precision)": ua, "F1": f1, "IoU": iou,
                              "support": cm.sum(1)}, index=names)
    summary = {"OA": tp.sum() / cm.sum(), "kappa": cohen_kappa_score(y_true, y_pred, labels=labels),
               "macro_F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
               "mIoU": iou.mean()}
    cm_df = pd.DataFrame(cm, index=[f"ref_{n}" for n in names], columns=[f"map_{n}" for n in names])
    return {"summary": summary, "per_class": per_class, "confusion_matrix": cm_df, "labels": labels}


def olofsson_area_estimate(map_classes, ref_classes, class_map, labels=None, pixel_area_ha=0.01,
                           class_names=None, z=1.96):
    """Stratified-estimator area & accuracy (Olofsson et al., 2014, RSE 148:42-57).

    map_classes / ref_classes: map label and reference label for each sample, where samples were
    drawn by STRATIFIED RANDOM sampling with the map classes as strata (the estimator assumes this).
    class_map: the full classified map (used to get mapped area weights W_i). 0 is ignored.
    pixel_area_ha: 10 m pixel = 0.01 ha, 30 m pixel = 0.09 ha."""
    labels = np.unique(class_map[class_map > 0]) if labels is None else np.asarray(labels)
    n = confusion_matrix(map_classes, ref_classes, labels=labels).astype(float)  # rows = MAP, cols = REF
    mapped_px = np.array([(class_map == l).sum() for l in labels], float)
    total_ha = mapped_px.sum() * pixel_area_ha
    W = mapped_px / mapped_px.sum()
    n_i = np.maximum(n.sum(1, keepdims=True), 1)
    p = W[:, None] * n / n_i                     # estimated area proportions p_ij
    p_j = p.sum(0)
    se_pj = np.sqrt((W[:, None] ** 2 * (n / n_i) * (1 - n / n_i) / np.maximum(n_i - 1, 1)).sum(0))
    ua = np.diag(p) / np.maximum(p.sum(1), 1e-12)
    pa = np.diag(p) / np.maximum(p_j, 1e-12)
    oa = np.diag(p).sum()
    # standard errors of accuracies (Olofsson 2014 eqs. 5-7)
    n_ii = np.diag(n); n_row = n.sum(1)
    se_ua = np.sqrt(ua * (1 - ua) / np.maximum(n_row - 1, 1))
    se_oa = np.sqrt((W ** 2 * ua * (1 - ua) / np.maximum(n_row - 1, 1)).sum())
    N_j = (mapped_px[:, None] / n_i * n).sum(0)  # estimated (pixel) totals of reference class j
    se_pa = np.zeros(len(labels))
    for j in range(len(labels)):
        term1 = mapped_px[j] ** 2 * (1 - pa[j]) ** 2 * ua[j] * (1 - ua[j]) / max(n_row[j] - 1, 1)
        others = [i for i in range(len(labels)) if i != j]
        term2 = pa[j] ** 2 * sum(mapped_px[i] ** 2 * n[i, j] / n_row[i] * (1 - n[i, j] / n_row[i])
                                 / max(n_row[i] - 1, 1) for i in others if n_row[i] > 0)
        se_pa[j] = np.sqrt((term1 + term2) / max(N_j[j], 1e-12) ** 2)
    names = [class_names.get(int(l), str(l)) if class_names else str(l) for l in labels]
    table = pd.DataFrame({
        "mapped_area_ha": mapped_px * pixel_area_ha,
        "adjusted_area_ha": p_j * total_ha,
        "area_CI_ha": z * se_pj * total_ha,
        "UA": ua, "UA_CI": z * se_ua, "PA": pa, "PA_CI": z * se_pa,
    }, index=names)
    return {"table": table, "OA": oa, "OA_CI": z * se_oa, "error_matrix_proportions":
            pd.DataFrame(p, index=[f"map_{x}" for x in names], columns=[f"ref_{x}" for x in names])}


def stratified_sample_sizes(class_map, labels, expected_ua, target_se_oa=0.01, min_per_class=50):
    """Total sample size n = (sum W_i S_i / S(O))^2 (Cochran / Olofsson eq. 13), then a
    compromise allocation: min_per_class for rare classes, rest proportional to area."""
    mapped = np.array([(class_map == l).sum() for l in labels], float)
    W = mapped / mapped.sum()
    S = np.sqrt(np.asarray(expected_ua) * (1 - np.asarray(expected_ua)))
    n = int(np.ceil((W * S).sum() / target_se_oa) ** 2)
    alloc = np.maximum(np.round(W * n), min_per_class).astype(int)
    return n, pd.Series(alloc, index=labels, name="n_samples")


def stratified_random_points(class_map, allocation, seed=0):
    """Draw stratified random sample pixels. Returns rows, cols, map_class arrays."""
    rng = np.random.default_rng(seed)
    R, C, M = [], [], []
    for cls, k in allocation.items():
        r, c = np.nonzero(class_map == cls)
        idx = rng.choice(r.size, min(int(k), r.size), replace=False)
        R.append(r[idx]); C.append(c[idx]); M.append(np.full(idx.size, cls))
    return np.concatenate(R), np.concatenate(C), np.concatenate(M)


def plot_confusion_matrix(cm_df, normalize=True, ax=None, title=None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    cm = cm_df.values
    data = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm.astype(int)
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", ax=ax,
                xticklabels=[c.replace("map_", "") for c in cm_df.columns],
                yticklabels=[c.replace("ref_", "") for c in cm_df.index], cbar=False)
    ax.set_xlabel("Predicted (map)"); ax.set_ylabel("Reference"); ax.set_title(title or "")
    return ax
