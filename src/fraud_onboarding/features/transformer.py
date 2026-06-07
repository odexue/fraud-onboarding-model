"""sklearn-compatible feature pipeline.

The pipeline is composed of:

1. :class:`DerivedFeatureAdder` — calls :func:`add_derived_features` on a copy.
2. A :class:`~sklearn.compose.ColumnTransformer` that handles numeric and
   categorical columns.

By default categorical columns are one-hot encoded and numeric columns are
passed through; an ``imputer`` step is applied to numeric columns for safety
(synthetic data is clean, but real onboarding records always have nulls).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fraud_onboarding.features.derived import add_derived_features

# Heavy-tailed monetary features: log1p before scaling so logistic regression
# doesn't see extreme dynamic range that destabilises lbfgs.
SKEWED_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "initial_deposit",
    "requested_credit_limit",
    "stated_income",
    "income_deposit_ratio",
)

NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "initial_deposit",
    "requested_credit_limit",
    "stated_income",
    "income_deposit_ratio",
    "name_email_similarity",
    "age_at_application",
    "application_hour",
    "application_dow",
    "apps_from_device_24h",
    "apps_from_ip_24h",
)

BINARY_FEATURES: Final[tuple[str, ...]] = (
    "is_night",
    "is_weekend",
    "state_ip_mismatch",
)

CATEGORICAL_FEATURES: Final[tuple[str, ...]] = (
    "channel",
    "product",
    "employment_status",
    "state",
    "email_domain_tier",
    "referral_source",
)


def feature_columns() -> list[str]:
    """Ordered list of input columns the preprocessor expects."""

    return [*NUMERIC_FEATURES, *BINARY_FEATURES, *CATEGORICAL_FEATURES]


class DerivedFeatureAdder(BaseEstimator, TransformerMixin):
    """Stateless transformer that delegates to :func:`add_derived_features`."""

    def fit(self, X: pd.DataFrame, y=None) -> DerivedFeatureAdder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_derived_features(X)

    def get_feature_names_out(self, input_features=None):
        return list(input_features) if input_features is not None else []


def build_preprocessor(*, scale_numeric: bool = False) -> Pipeline:
    """Build the feature pipeline.

    Parameters
    ----------
    scale_numeric : bool
        If True, apply :class:`~sklearn.preprocessing.StandardScaler` to numeric
        columns (recommended for logistic regression). Tree-based learners such
        as XGBoost don't need scaling.
    """

    numeric_steps: list[tuple[str, BaseEstimator]] = [
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    skewed_steps: list[tuple[str, BaseEstimator]] = [
        ("impute", SimpleImputer(strategy="median")),
        (
            "log1p",
            FunctionTransformer(np.log1p, feature_names_out="one-to-one", validate=False),
        ),
    ]
    if scale_numeric:
        skewed_steps.append(("scale", StandardScaler()))
    skewed_pipeline = Pipeline(steps=skewed_steps)

    binary_pipeline = Pipeline(
        steps=[("impute", SimpleImputer(strategy="most_frequent"))]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=10,
                ),
            ),
        ]
    )

    non_skewed = [c for c in NUMERIC_FEATURES if c not in SKEWED_NUMERIC_FEATURES]
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, non_skewed),
            ("num_skewed", skewed_pipeline, list(SKEWED_NUMERIC_FEATURES)),
            ("bin", binary_pipeline, list(BINARY_FEATURES)),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("derive", DerivedFeatureAdder()),
            ("columns", column_transformer),
        ]
    )
