"""Derived features computed from the raw onboarding payload.

These are deterministic, stateless functions of one application record. The
sklearn transformer in :mod:`fraud_onboarding.features.transformer` calls
:func:`add_derived_features` first, then feeds the augmented frame through a
:class:`~sklearn.compose.ColumnTransformer`.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Final

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from fraud_onboarding.data.generator import (
    DISPOSABLE_DOMAINS,
    FREE_DOMAINS,
    PAID_DOMAINS,
)

DOMAIN_TIER_DISPOSABLE: Final[str] = "disposable"
DOMAIN_TIER_FREE: Final[str] = "free"
DOMAIN_TIER_PAID: Final[str] = "paid"
DOMAIN_TIER_OTHER: Final[str] = "other"


def _email_domain_tier(email: str) -> str:
    if not isinstance(email, str) or "@" not in email:
        return DOMAIN_TIER_OTHER
    domain = email.rsplit("@", 1)[-1].lower()
    if domain in DISPOSABLE_DOMAINS:
        return DOMAIN_TIER_DISPOSABLE
    if domain in FREE_DOMAINS:
        return DOMAIN_TIER_FREE
    if domain in PAID_DOMAINS:
        return DOMAIN_TIER_PAID
    return DOMAIN_TIER_OTHER


def _name_email_similarity(full_name: str, email: str) -> float:
    if not isinstance(full_name, str) or not isinstance(email, str) or "@" not in email:
        return 0.0
    local = email.split("@", 1)[0]
    return float(fuzz.token_set_ratio(full_name.lower(), local.lower())) / 100.0


def _age_at(application_ts: datetime, dob: date) -> float:
    if pd.isna(application_ts) or pd.isna(dob):
        return np.nan
    ts = pd.Timestamp(application_ts).to_pydatetime()
    dob_d = dob if isinstance(dob, date) else pd.Timestamp(dob).date()
    years = ts.year - dob_d.year
    if (ts.month, ts.day) < (dob_d.month, dob_d.day):
        years -= 1
    return float(years)


def _income_deposit_ratio(income: float, deposit: float) -> float:
    if pd.isna(income) or pd.isna(deposit) or income <= 0:
        return np.nan
    # Clip to a robust range so logistic regression doesn't blow up on outliers.
    return float(min(deposit / income, 1_000.0))


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame with derived feature columns appended."""

    out = df.copy()
    ts = pd.to_datetime(out["application_ts"])
    out["application_hour"] = ts.dt.hour.astype("int16")
    out["application_dow"] = ts.dt.dayofweek.astype("int16")
    out["is_night"] = ((ts.dt.hour < 6) | (ts.dt.hour >= 22)).astype("int8")
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype("int8")

    out["email_domain_tier"] = out["email"].map(_email_domain_tier).astype("string")
    out["name_email_similarity"] = [
        _name_email_similarity(n, e)
        for n, e in zip(out["full_name"], out["email"], strict=False)
    ]

    out["age_at_application"] = [
        _age_at(ts_, dob_) for ts_, dob_ in zip(ts, out["dob"], strict=False)
    ]
    out["income_deposit_ratio"] = [
        _income_deposit_ratio(i, d)
        for i, d in zip(out["stated_income"], out["initial_deposit"], strict=False)
    ]

    if "ip_state" in out.columns:
        out["state_ip_mismatch"] = (
            out["state"].astype("string").str.upper()
            != out["ip_state"].astype("string").str.upper()
        ).astype("int8")
    else:
        out["state_ip_mismatch"] = 0

    out["apps_from_device_24h"] = out.get(
        "apps_from_device_24h", pd.Series(1, index=out.index)
    ).fillna(1).astype("int32")
    out["apps_from_ip_24h"] = out.get(
        "apps_from_ip_24h", pd.Series(1, index=out.index)
    ).fillna(1).astype("int32")
    return out
