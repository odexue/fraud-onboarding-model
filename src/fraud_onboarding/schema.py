"""Pydantic models for the onboarding application payload and scoring responses."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class Channel(StrEnum):
    WEB = "web"
    MOBILE = "mobile"
    BRANCH = "branch"


class Product(StrEnum):
    CHECKING = "checking"
    SAVINGS = "savings"
    CREDIT = "credit"


class EmploymentStatus(StrEnum):
    EMPLOYED = "employed"
    SELF_EMPLOYED = "self_employed"
    STUDENT = "student"
    RETIRED = "retired"
    UNEMPLOYED = "unemployed"


class Decision(StrEnum):
    APPROVE = "approve"
    REVIEW = "review"
    REJECT = "reject"


class OnboardingApplication(BaseModel):
    """Single onboarding application record.

    Field set mirrors what a retail bank's onboarding flow typically captures.
    Free-form PII (full_name, email, etc.) is accepted so the model can derive
    similarity features; the serving layer logs only a hashed application_id.
    """

    model_config = ConfigDict(extra="forbid", frozen=False)

    application_id: str = Field(min_length=1, max_length=64)
    application_ts: datetime

    full_name: str = Field(min_length=1, max_length=128)
    dob: date
    ssn_last4: str = Field(pattern=r"^\d{4}$")
    email: EmailStr
    phone: str = Field(min_length=7, max_length=20)
    street: str
    city: str
    state: str = Field(min_length=2, max_length=2, description="US state code, e.g. NY")
    zip: str = Field(pattern=r"^\d{5}(-\d{4})?$")

    channel: Channel
    ip: str
    device_fingerprint: str = Field(min_length=4, max_length=128)
    user_agent: str = ""
    referral_source: str = ""

    product: Product
    initial_deposit: float = Field(ge=0.0)
    requested_credit_limit: float = Field(default=0.0, ge=0.0)
    employment_status: EmploymentStatus
    stated_income: float = Field(ge=0.0)

    apps_from_device_24h: int = Field(default=1, ge=0)
    apps_from_ip_24h: int = Field(default=1, ge=0)
    ip_state: str | None = Field(default=None, max_length=2)

    @field_validator("state", "ip_state")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.upper() if v else v

    @field_validator("dob")
    @classmethod
    def _dob_not_future(cls, v: date) -> date:
        if v >= date.today():
            raise ValueError("dob must be in the past")
        return v


class ReasonCode(BaseModel):
    feature: str
    contribution: float = Field(description="Signed contribution (positive = drives risk up)")


class ScoreResponse(BaseModel):
    application_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    decision: Decision
    model_name: str
    model_version: str
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    trace_id: str | None = Field(
        default=None,
        description="MLflow trace id for this scoring event; open it in the MLflow UI to "
        "leave human feedback. Null when tracing is disabled or unavailable.",
    )


class BatchScoreRequest(BaseModel):
    applications: list[OnboardingApplication] = Field(min_length=1)


class BatchScoreResponse(BaseModel):
    results: list[ScoreResponse]


class HealthResponse(BaseModel):
    status: str = "ok"


class ReadinessResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
