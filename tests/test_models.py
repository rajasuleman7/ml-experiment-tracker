
"""Tests for model definitions."""
import os, sys, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from models import get_models
from data   import load_dataset
import numpy as np


def test_all_models_present():
    models = get_models()
    for name in ("logistic_regression", "random_forest",
                 "gradient_boosting", "svm"):
        assert name in models

def test_models_have_param_grids():
    for name, (pipe, grid) in get_models().items():
        assert len(grid) > 0, f"{name} has empty param grid"

def test_pipelines_fit_and_predict():
    X_tr, _, X_te, y_tr, _, y_te = load_dataset(n_samples=200)
    for name, (pipe, _) in get_models().items():
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        assert len(preds) == len(y_te)
        assert set(preds).issubset({0, 1})

def test_pipelines_have_predict_proba():
    X_tr, _, X_te, y_tr, _, _ = load_dataset(n_samples=200)
    for name, (pipe, _) in get_models().items():
        pipe.fit(X_tr, y_tr)
        assert hasattr(pipe, "predict_proba"), f"{name} missing predict_proba"
        proba = pipe.predict_proba(X_te)
        assert proba.shape[1] == 2
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
