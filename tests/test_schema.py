"""Validation tests for the pydantic schemas."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest
from pydantic import ValidationError

from fraud_onboarding.schema import (
    Channel,
    EmploymentStatus,
    OnboardingApplication,
    Product,
)


def _valid_payload() -> dict:
    return {
        "application_id": "abc123",
        "application_ts": datetime(2026, 1, 1, 12, 0, 0),
        "full_name": "Jane Doe",
        "dob": date(1990, 5, 1),
        "ssn_last4": "1234",
        "email": "jane.doe@example.com",
        "phone": "+1-202-555-0143",
        "street": "123 Main St",
        "city": "Springfield",
        "state": "IL",
        "zip": "62704",
        "channel": Channel.WEB,
        "ip": "192.0.2.10",
        "device_fingerprint": "abcd1234efgh5678",
        "user_agent": "Mozilla/5.0",
        "referral_source": "organic",
        "product": Product.CHECKING,
        "initial_deposit": 100.0,
        "requested_credit_limit": 0.0,
        "employment_status": EmploymentStatus.EMPLOYED,
        "stated_income": 50_000.0,
        "ip_state": "IL",
    }


def test_valid_application_parses() -> None:
    app_ = OnboardingApplication.model_validate(_valid_payload())
    assert app_.state == "IL"
    assert app_.ip_state == "IL"


def test_state_uppercased() -> None:
    payload = {**_valid_payload(), "state": "il", "ip_state": "ny"}
    app_ = OnboardingApplication.model_validate(payload)
    assert app_.state == "IL"
    assert app_.ip_state == "NY"


def test_invalid_email_rejected() -> None:
    payload = {**_valid_payload(), "email": "not-an-email"}
    with pytest.raises(ValidationError):
        OnboardingApplication.model_validate(payload)


def test_future_dob_rejected() -> None:
    payload = {**_valid_payload(), "dob": date.today() + timedelta(days=1)}
    with pytest.raises(ValidationError):
        OnboardingApplication.model_validate(payload)


def test_bad_ssn_rejected() -> None:
    payload = {**_valid_payload(), "ssn_last4": "12"}
    with pytest.raises(ValidationError):
        OnboardingApplication.model_validate(payload)


def test_negative_deposit_rejected() -> None:
    payload = {**_valid_payload(), "initial_deposit": -1.0}
    with pytest.raises(ValidationError):
        OnboardingApplication.model_validate(payload)


def test_extra_fields_forbidden() -> None:
    payload = {**_valid_payload(), "unknown_field": "x"}
    with pytest.raises(ValidationError):
        OnboardingApplication.model_validate(payload)
