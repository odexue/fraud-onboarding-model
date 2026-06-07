"""Tests for the synthetic onboarding data generator."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_onboarding.data.generator import (
    CHANNELS,
    FRAUD_TYPES,
    PRODUCTS,
    SyntheticOnboardingGenerator,
)
from fraud_onboarding.data.splits import temporal_split


def test_generator_shape_and_types(tiny_dataset: pd.DataFrame) -> None:
    df = tiny_dataset
    assert len(df) == 1_000
    expected = {
        "application_id",
        "application_ts",
        "full_name",
        "dob",
        "ssn_last4",
        "email",
        "is_fraud",
        "fraud_type",
        "ip_state",
    }
    assert expected.issubset(df.columns)
    assert df["channel"].isin(CHANNELS).all()
    assert df["product"].isin(PRODUCTS).all()
    assert df["fraud_type"].isin(FRAUD_TYPES).all()


def test_fraud_rate_close_to_target(tiny_dataset: pd.DataFrame) -> None:
    fraud_rate = tiny_dataset["is_fraud"].mean()
    assert 0.07 <= fraud_rate <= 0.13


def test_reproducible_under_seed() -> None:
    a = SyntheticOnboardingGenerator(n_rows=200, seed=99).generate()
    b = SyntheticOnboardingGenerator(n_rows=200, seed=99).generate()
    pd.testing.assert_frame_equal(a, b)


def test_invalid_fraud_rate_rejected() -> None:
    with pytest.raises(ValueError):
        SyntheticOnboardingGenerator(n_rows=100, fraud_rate=0.0)
    with pytest.raises(ValueError):
        SyntheticOnboardingGenerator(n_rows=100, fraud_rate=0.6)


def test_temporal_split_partitions_in_order(tiny_dataset: pd.DataFrame) -> None:
    split = temporal_split(tiny_dataset)
    assert len(split.train) + len(split.val) + len(split.test) == len(tiny_dataset)
    assert split.train["application_ts"].max() <= split.val["application_ts"].min()
    assert split.val["application_ts"].max() <= split.test["application_ts"].min()


def test_temporal_split_validates_fracs(tiny_dataset: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        temporal_split(tiny_dataset, train_frac=0.8, val_frac=0.3)
