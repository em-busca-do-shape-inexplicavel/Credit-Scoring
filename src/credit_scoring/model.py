"""Frozen educational baseline: no automatic lending decisions."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Exclude ID and sex; exclusion alone does not establish fairness.
CATEGORICAL = ["X3", "X4", *[f"X{i}" for i in range(6, 12)]]
NUMERIC = ["X1", "X5", *[f"X{i}" for i in range(12, 24)]]


def build_model():
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], remainder="drop")
    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def select_threshold(y, probability):
    """Maximize validation F1 over a predefined grid; ties choose lower threshold."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, probability >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y, probability, threshold):
    predicted = probability >= threshold
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }
