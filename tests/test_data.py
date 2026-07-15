
"""Unit tests for data module."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_dataset


def test_shapes():
    X_tr, X_v, X_te, y_tr, y_v, y_te = load_dataset(n_samples=400)
    assert X_tr.shape[1] == X_v.shape[1] == X_te.shape[1]
    assert len(X_tr) == len(y_tr)
    assert len(X_v)  == len(y_v)
    assert len(X_te) == len(y_te)

def test_no_overlap():
    X_tr, X_v, X_te, *_ = load_dataset(n_samples=400)
    total = len(X_tr) + len(X_v) + len(X_te)
    assert total == 400

def test_binary_labels():
    *_, y_tr, y_v, y_te = load_dataset(n_samples=400)
    for y in (y_tr, y_v, y_te):
        assert set(y).issubset({0, 1})

def test_reproducibility():
    a = load_dataset(n_samples=200, seed=1)
    b = load_dataset(n_samples=200, seed=1)
    import numpy as np
    np.testing.assert_array_equal(a[0], b[0])

def test_class_balance():
    *_, y_tr, _, _ = load_dataset(n_samples=2000)
    import numpy as np
    counts = np.bincount(y_tr)
    ratio  = counts.min() / counts.max()
    assert ratio > 0.4   # Not wildly imbalanced
