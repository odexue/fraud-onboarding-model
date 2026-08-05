"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from fraud_onboarding.config import Settings, get_settings
from fraud_onboarding.data.generator import SyntheticOnboardingGenerator
from fraud_onboarding.models.xgboost_model import build_xgboost
from fraud_onboarding.serving.loader import LoadedModel


@pytest.fixture(scope="session")
def small_dataset() -> pd.DataFrame:
    """5k synthetic onboarding records for fast tests."""

    return SyntheticOnboardingGenerator(n_rows=5_000, fraud_rate=0.05, seed=7).generate()


@pytest.fixture(scope="session")
def tiny_dataset() -> pd.DataFrame:
    """~1k records for very fast component-level tests."""

    return SyntheticOnboardingGenerator(n_rows=1_000, fraud_rate=0.1, seed=11).generate()


@pytest.fixture(scope="session")
def trained_pipeline(tiny_dataset: pd.DataFrame) -> BaseEstimator:
    """A fitted XGBoost pipeline (no calibration) suitable for serving tests."""

    label = tiny_dataset["is_fraud"].astype(int).to_numpy()
    features = tiny_dataset.drop(columns=["is_fraud", "fraud_type"])
    pipeline = build_xgboost(y_train=label, n_estimators=50, max_depth=4)
    pipeline.fit(features, label)
    return pipeline


@pytest.fixture()
def settings_no_mlflow(monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Reset cached settings and disable MLflow side effects for the test."""

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:./mlruns_test_unused")
    monkeypatch.setenv("API_BEARER_TOKEN", "test-token")
    monkeypatch.setenv("TRACING_ENABLED", "false")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture()
def loaded_model_factory(trained_pipeline: BaseEstimator) -> Any:
    """Factory that returns a LoadedModel wrapping the fitted pipeline."""

    def _factory(_settings: Settings) -> LoadedModel:
        # Wrap so .predict_proba is the standard sklearn shape (n, 2).
        class _Wrapper:
            def __init__(self, inner: BaseEstimator) -> None:
                self._inner = inner

            def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
                return self._inner.predict_proba(X)

        return LoadedModel(
            model=_Wrapper(trained_pipeline),
            model_name="fraud_onboarding_test",
            model_version="1",
            review_threshold=0.3,
            reject_threshold=0.7,
        )

    return _factory
