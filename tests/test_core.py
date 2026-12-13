"""Fast checks of the non-DL pipeline on a small synthetic scene: `pytest -q`."""
import numpy as np
import pytest

from lulc import change, indices, metrics, ml, sampling, synthetic


@pytest.fixture(scope="module")
def scene():
    return synthetic.make_scene(160, 160, seed=1)


def test_indices_shape(scene):
    img1 = scene[0]
    f, names = indices.add_indices(img1, indices.SENTINEL2_6)
    assert f.shape[0] == img1.shape[0] + 4 and len(names) == f.shape[0]


@pytest.mark.parametrize("name", ["rf", "svm", "xgb", "lgbm", "knn"])
def test_models_beat_chance(scene, name):
    img1, _, t1, _ = scene
    lab = np.zeros_like(t1); lab[::3, ::3] = t1[::3, ::3]
    X, y, r, c = sampling.extract_samples(img1, lab)
    tr, te = sampling.spatial_split(r, c, y, block_size=32)
    m = ml.get_model(name).fit(X[tr], y[tr])
    assert metrics.accuracy_report(y[te], m.predict(X[te]))["summary"]["OA"] > 0.6
    cmap = ml.predict_image(m, img1)
    assert cmap.shape == t1.shape and set(np.unique(cmap)) <= set(np.unique(y))


def test_olofsson_perfect_map(scene):
    t1 = scene[2]
    labels = np.unique(t1)
    n, alloc = metrics.stratified_sample_sizes(t1, labels, [0.8] * len(labels))
    r, c, m = metrics.stratified_random_points(t1, alloc)
    out = metrics.olofsson_area_estimate(m, t1[r, c], t1, labels, 0.01)
    assert out["OA"] == pytest.approx(1.0)
    assert np.allclose(out["table"].adjusted_area_ha, out["table"].mapped_area_ha)


def test_transition_matrix_conserves_area(scene):
    _, _, t1, t2 = scene
    labels = np.unique(np.concatenate([t1.ravel(), t2.ravel()]))
    tm = change.transition_matrix(t1, t2, labels, pixel_area_ha=1)
    assert tm.values.sum() == t1.size
    assert np.allclose(change.change_summary(tm).net_change.sum(), 0)


def test_cva_detects_change(scene):
    img1, img2, t1, t2 = scene
    mag, _ = change.cva(img1, img2)
    assert mag[t1 != t2].mean() > mag[t1 == t2].mean()
