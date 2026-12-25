from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.splits import build_preprocessor


class SexRuleBaseline(BaseEstimator, ClassifierMixin):
    """Naive baseline: predicts survival based on Sex == 'female'."""

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        is_female = (X["Sex"].astype(str).to_numpy() == "female").astype(float)
        prob_1 = np.clip(is_female * 0.74 + (1.0 - is_female) * 0.19, 1e-6, 1.0 - 1e-6)
        prob_0 = 1.0 - prob_1
        return np.column_stack([prob_0, prob_1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_model(name: str, seed: int = 42):
    if name == "sex_rule":
        return SexRuleBaseline()
    if name == "logreg":
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        return Pipeline([("prep", build_preprocessor()), ("clf", clf)])
    if name == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([("prep", build_preprocessor()), ("clf", clf)])
    raise ValueError(f"Unknown model name: {name!r}. Use 'sex_rule', 'logreg', or 'rf'.")
