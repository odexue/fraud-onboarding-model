"""Logistic regression baseline."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_onboarding.features.transformer import build_preprocessor


def build_baseline(random_state: int = 42) -> Pipeline:
    """Logistic regression with balanced class weights for the imbalanced label."""

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
