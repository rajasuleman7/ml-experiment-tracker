
"""Model definitions -- scikit-learn classifiers for experiment comparison."""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def get_models():
    """Return a dict of (name -> (pipeline, param_grid))."""
    return {
        "logistic_regression": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", LogisticRegression(max_iter=1000, random_state=42))]),
            {"model__C": [0.01, 0.1, 1.0, 10.0],
             "model__solver": ["lbfgs", "saga"]},
        ),
        "random_forest": (
            Pipeline([("model", RandomForestClassifier(random_state=42))]),
            {"model__n_estimators": [100, 200],
             "model__max_depth": [None, 5, 10],
             "model__min_samples_split": [2, 5]},
        ),
        "gradient_boosting": (
            Pipeline([("model", GradientBoostingClassifier(random_state=42))]),
            {"model__n_estimators": [100, 200],
             "model__learning_rate": [0.05, 0.1, 0.2],
             "model__max_depth": [3, 5]},
        ),
        "svm": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", SVC(probability=True, random_state=42))]),
            {"model__C": [0.1, 1.0, 10.0],
             "model__kernel": ["rbf", "linear"]},
        ),
    }
