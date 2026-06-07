"""XGBoost fraud classifier."""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from fraud_onboarding.features.transformer import build_preprocessor


def build_xgboost(
    *,
    y_train: np.ndarray | None = None,
    n_estimators: int = 400,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.9,
    colsample_bytree: float = 0.9,
    reg_lambda: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Build an XGBoost pipeline with imbalance-aware ``scale_pos_weight``.

    If ``y_train`` is provided, ``scale_pos_weight`` is set to ``neg / pos``;
    otherwise it defaults to 1.0 (caller can override later).
    """

    if y_train is not None and len(y_train) > 0:
        pos = float(np.sum(y_train == 1))
        neg = float(np.sum(y_train == 0))
        scale_pos_weight = (neg / pos) if pos > 0 else 1.0
    else:
        scale_pos_weight = 1.0

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    reg_lambda=reg_lambda,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    scale_pos_weight=scale_pos_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )
