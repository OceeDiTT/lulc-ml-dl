"""Classical machine-learning classifiers for pixel-based LULC mapping."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


class EncodedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps any classifier so arbitrary class codes (e.g. 1..K, 11, 21) work with
    libraries that require 0..K-1 labels (XGBoost, LightGBM)."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y, **kw):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.le_.transform(y), **kw)
        return self

    def predict(self, X):
        return self.le_.inverse_transform(np.asarray(self.estimator_.predict(X)).astype(int).ravel())

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def get_model(name, n_jobs=-1, random_state=42, **params):
    """Factory for well-established LULC classifiers: rf | svm | xgb | lgbm | knn."""
    name = name.lower()
    if name == "rf":
        base = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                                      class_weight="balanced", n_jobs=n_jobs, random_state=random_state)
    elif name == "svm":
        # Platt-scaled probabilities via CalibratedClassifierCV (SVC(probability=True) is deprecated)
        svc = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", random_state=random_state)
        base = make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, ensemble=False, cv=3))
    elif name == "xgb":
        from xgboost import XGBClassifier
        base = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=n_jobs, random_state=random_state)
    elif name == "lgbm":
        from lightgbm import LGBMClassifier
        base = LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                              n_jobs=n_jobs, random_state=random_state, verbose=-1)
    elif name == "knn":
        base = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=n_jobs))
    else:
        raise ValueError(f"Unknown model '{name}'")
    if params:
        base.set_params(**params)
    return EncodedClassifier(base)


# Search spaces (keys are prefixed for EncodedClassifier -> estimator)
PARAM_SPACES = {
    "rf":   {"estimator__n_estimators": [200, 500, 800], "estimator__max_features": ["sqrt", "log2", 0.3],
             "estimator__min_samples_leaf": [1, 2, 5]},
    "svm":  {"estimator__calibratedclassifiercv__estimator__C": [1, 10, 100, 1000],
             "estimator__calibratedclassifiercv__estimator__gamma": ["scale", 0.01, 0.1, 1]},
    "xgb":  {"estimator__max_depth": [4, 6, 8], "estimator__learning_rate": [0.03, 0.1, 0.2],
             "estimator__n_estimators": [200, 400, 800]},
    "lgbm": {"estimator__num_leaves": [31, 63, 127], "estimator__learning_rate": [0.03, 0.05, 0.1],
             "estimator__n_estimators": [200, 400, 800]},
    "knn":  {"estimator__kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15]},
}


def tune_model(name, X, y, groups, n_iter=10, cv=4, scoring="f1_macro", random_state=42, n_jobs=-1):
    """Randomised hyper-parameter search with spatially grouped CV (GroupKFold on spatial blocks)."""
    # inner models single-threaded; parallelism comes from the CV folds
    search = RandomizedSearchCV(get_model(name, n_jobs=1),
                                PARAM_SPACES[name], n_iter=n_iter, cv=GroupKFold(cv), scoring=scoring,
                                random_state=random_state, n_jobs=n_jobs, refit=True)
    search.fit(X, y, groups=groups)
    return search


def predict_image(model, image, mask=None, block=256, proba=False, nodata_value=0):
    """Classify a (bands, rows, cols) image block-by-block (memory safe).
    Returns class map (uint8/uint16) and optionally per-class probabilities (K, rows, cols)."""
    b, h, w = image.shape
    cmap = np.full((h, w), nodata_value, dtype="uint16")
    pmap = np.zeros((len(model.classes_), h, w), "float32") if proba else None
    for r in range(0, h, block):
        for c in range(0, w, block):
            tile = image[:, r:r + block, c:c + block]
            th, tw = tile.shape[1:]
            X = tile.reshape(b, -1).T
            valid = np.isfinite(X).all(1)
            if mask is not None:
                valid &= ~mask[r:r + block, c:c + block].ravel()
            if not valid.any():
                continue
            out = np.full(th * tw, nodata_value, "uint16")
            out[valid] = model.predict(X[valid])
            cmap[r:r + th, c:c + tw] = out.reshape(th, tw)
            if proba:
                p = np.zeros((th * tw, len(model.classes_)), "float32")
                p[valid] = model.predict_proba(X[valid])
                pmap[:, r:r + th, c:c + tw] = p.T.reshape(-1, th, tw)
    cmap = cmap.astype("uint8") if cmap.max() < 256 else cmap
    return (cmap, pmap) if proba else cmap


def feature_importance(model, feature_names):
    """Impurity importances for tree models (use sklearn.inspection.permutation_importance for SVM/kNN)."""
    import pandas as pd
    est = model.estimator_
    if not hasattr(est, "feature_importances_"):
        return None
    imp = est.feature_importances_
    return pd.Series(imp / imp.sum(), index=feature_names).sort_values(ascending=False)
