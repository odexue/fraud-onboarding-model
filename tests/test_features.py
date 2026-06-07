"""Tests for derived features and the sklearn preprocessor."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from fraud_onboarding.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_derived_features,
    build_preprocessor,
)
from fraud_onboarding.features.derived import (
    DOMAIN_TIER_DISPOSABLE,
    DOMAIN_TIER_FREE,
    DOMAIN_TIER_OTHER,
)


def _row(**overrides) -> dict:
    base = {
        "application_ts": datetime(2026, 1, 15, 23, 30, 0),
        "full_name": "Jane Doe",
        "dob": date(1990, 5, 1),
        "email": "jane.doe@gmail.com",
        "state": "CA",
        "ip_state": "CA",
        "initial_deposit": 500.0,
        "stated_income": 80_000.0,
        "apps_from_device_24h": 1,
        "apps_from_ip_24h": 1,
    }
    base.update(overrides)
    return base


def test_derived_features_added() -> None:
    df = pd.DataFrame([_row(), _row(email="x@mailinator.com")])
    out = add_derived_features(df)
    for col in (
        "application_hour",
        "is_night",
        "is_weekend",
        "email_domain_tier",
        "name_email_similarity",
        "age_at_application",
        "income_deposit_ratio",
        "state_ip_mismatch",
    ):
        assert col in out.columns
    assert (out["is_night"] == 1).all()  # 23:30 is night


def test_email_domain_tiering() -> None:
    df = pd.DataFrame(
        [
            _row(email="a@gmail.com"),
            _row(email="b@mailinator.com"),
            _row(email="c@example.org"),
        ]
    )
    out = add_derived_features(df)
    assert list(out["email_domain_tier"]) == [
        DOMAIN_TIER_FREE,
        DOMAIN_TIER_DISPOSABLE,
        DOMAIN_TIER_OTHER,
    ]


def test_state_ip_mismatch_flag() -> None:
    df = pd.DataFrame([_row(state="CA", ip_state="NY"), _row(state="NY", ip_state="NY")])
    out = add_derived_features(df)
    assert list(out["state_ip_mismatch"]) == [1, 0]


def test_derived_features_deterministic(tiny_dataset: pd.DataFrame) -> None:
    a = add_derived_features(tiny_dataset)
    b = add_derived_features(tiny_dataset)
    pd.testing.assert_frame_equal(a, b)


def test_preprocessor_round_trip(tiny_dataset: pd.DataFrame) -> None:
    pipeline = build_preprocessor(scale_numeric=False)
    X = tiny_dataset.drop(columns=["is_fraud", "fraud_type"])
    transformed = pipeline.fit_transform(X)
    assert transformed.shape[0] == len(tiny_dataset)
    assert transformed.shape[1] >= len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    assert not np.isnan(transformed).any()
