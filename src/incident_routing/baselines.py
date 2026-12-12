"""Two baselines to beat:
(a) the original intake routing  -- was the first-event group the final group?
(b) a scikit-learn model on the same intake features (one-hot codes).
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config, features


def intake_routing_accuracy(df):
    """Share of incidents whose first-event group equals the final group.

    Only counts incidents where the intake group is known (some are missing).
    """
    known = df[df[config.INTAKE_GROUP].notna()]
    correct = (known[config.INTAKE_GROUP] == known[config.TARGET]).sum()
    return correct / len(known), len(known)


def train_sklearn(history):
    """One-hot + logistic regression on intake features -> final group."""
    x = features.feature_frame(history)
    y = history[config.TARGET]

    model = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ("clf", LogisticRegression(max_iter=1000, random_state=config.SEED)),
    ])
    model.fit(x, y)
    return model


def sklearn_accuracy(model, df):
    x = features.feature_frame(df)
    preds = model.predict(x)
    acc = (preds == df[config.TARGET].values).mean()
    return acc, preds
