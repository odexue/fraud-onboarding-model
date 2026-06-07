"""Smoke test for the end-to-end training pipeline (without MLflow)."""

from __future__ import annotations

import pandas as pd

from fraud_onboarding.training.threshold import pick_thresholds
from fraud_onboarding.training.train import train_from_dataframe


def test_train_smoke(small_dataset: pd.DataFrame) -> None:
    result = train_from_dataframe(
        small_dataset, register_model=False, log_to_mlflow=False
    )
    assert result.run_id == "local"
    assert "test_xgb_pr_auc" in result.xgboost_metrics
    # PR-AUC should clearly beat the base rate (~0.05).
    assert result.xgboost_metrics["test_xgb_pr_auc"] > 0.25
    assert 0.0 <= result.thresholds.review < result.thresholds.reject <= 1.0


def test_threshold_picker_recovers_obvious_split() -> None:
    # Perfectly separable scores: the picker should set a threshold above 0.5
    # such that review/reject correctly catches all positives.
    y_true = [0] * 50 + [1] * 50
    y_score = [0.1] * 50 + [0.9] * 50
    thresholds = pick_thresholds(
        y_true, y_score, cost_fn=1000, cost_fp_review=1, cost_fp_reject=10
    )
    assert thresholds.review > 0.1
    assert thresholds.reject > thresholds.review
    assert thresholds.expected_cost_per_application < 1.0
