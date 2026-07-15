
"""Generate and load the classification dataset."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def load_dataset(n_samples=2000, n_features=20, n_informative=12, seed=42):
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_informative, n_redundant=4,
        n_classes=2, class_sep=1.2, random_state=seed,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=seed, stratify=y_train)
    return X_train, X_val, X_test, y_train, y_val, y_test
