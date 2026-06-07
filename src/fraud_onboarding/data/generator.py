"""Synthetic onboarding-application generator.

Produces realistic-looking onboarding records with injected fraud patterns so a
supervised classifier has something learnable. Output is a pandas DataFrame whose
schema is a superset of :class:`fraud_onboarding.schema.OnboardingApplication`.

The patterns are intentionally simple and observable from the features below — the
goal is a usable synthetic dataset, not a real fraud simulator.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

import numpy as np
import pandas as pd
from faker import Faker

CHANNELS: Final[tuple[str, ...]] = ("web", "mobile", "branch")
PRODUCTS: Final[tuple[str, ...]] = ("checking", "savings", "credit")
EMPLOYMENT: Final[tuple[str, ...]] = (
    "employed",
    "self_employed",
    "student",
    "retired",
    "unemployed",
)
US_STATES: Final[tuple[str, ...]] = (
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
)
FRAUD_TYPES: Final[tuple[str, ...]] = (
    "none",
    "synthetic_identity",
    "velocity_ring",
    "ato_proxy",
    "mule",
)
DISPOSABLE_DOMAINS: Final[tuple[str, ...]] = (
    "mailinator.com",
    "guerrillamail.com",
    "tempmail.io",
    "10minutemail.com",
    "yopmail.com",
)
FREE_DOMAINS: Final[tuple[str, ...]] = (
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "icloud.com",
)
PAID_DOMAINS: Final[tuple[str, ...]] = (
    "fastmail.com",
    "protonmail.com",
    "pm.me",
)


@dataclass
class SyntheticOnboardingGenerator:
    """Generates a synthetic onboarding-application DataFrame.

    Parameters
    ----------
    n_rows : int
        Number of records to generate.
    fraud_rate : float
        Approximate proportion of records labelled ``is_fraud=True``. The actual
        rate will be within ~1 percentage point of this target.
    start_ts, end_ts : datetime
        Inclusive bounds for ``application_ts``. Records are uniformly distributed
        across this window then sorted ascending (so a temporal split is meaningful).
    seed : int
        Master RNG seed. Faker and numpy are both seeded for reproducibility.
    fraud_type_weights : dict[str, float] | None
        Optional override of relative weights for each fraud subtype. Keys must be
        a subset of :data:`FRAUD_TYPES` minus ``"none"``.
    """

    n_rows: int = 50_000
    fraud_rate: float = 0.03
    start_ts: datetime = field(
        default_factory=lambda: datetime(2025, 1, 1, tzinfo=None)
    )
    end_ts: datetime = field(default_factory=lambda: datetime(2026, 1, 1, tzinfo=None))
    seed: int = 42
    fraud_type_weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.fraud_rate < 0.5:
            raise ValueError("fraud_rate must be in (0, 0.5)")
        if self.end_ts <= self.start_ts:
            raise ValueError("end_ts must be strictly after start_ts")
        if self.n_rows < 1:
            raise ValueError("n_rows must be positive")

    def generate(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        faker = Faker("en_US")
        Faker.seed(self.seed)

        n = self.n_rows
        is_fraud = rng.random(n) < self.fraud_rate
        fraud_subtypes = self._assign_fraud_subtypes(is_fraud, rng)

        timestamps = self._random_timestamps(n, rng)

        records = [
            self._make_record(faker, rng, ts, fraud_subtypes[i])
            for i, ts in enumerate(timestamps)
        ]
        df = pd.DataFrame.from_records(records)
        df["is_fraud"] = is_fraud
        df["fraud_type"] = fraud_subtypes

        df = self._inject_velocity_rings(df, rng)
        df = df.sort_values("application_ts").reset_index(drop=True)
        return df

    def _assign_fraud_subtypes(
        self, is_fraud: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        subtypes_pool = tuple(t for t in FRAUD_TYPES if t != "none")
        weights = self.fraud_type_weights or {
            "synthetic_identity": 0.4,
            "velocity_ring": 0.25,
            "ato_proxy": 0.2,
            "mule": 0.15,
        }
        unknown = set(weights) - set(subtypes_pool)
        if unknown:
            raise ValueError(f"unknown fraud subtypes in weights: {sorted(unknown)}")
        probs = np.array([weights.get(t, 0.0) for t in subtypes_pool], dtype=float)
        probs = probs / probs.sum()

        out = np.full(is_fraud.shape, "none", dtype=object)
        if is_fraud.any():
            out[is_fraud] = rng.choice(subtypes_pool, size=int(is_fraud.sum()), p=probs)
        return out

    def _random_timestamps(self, n: int, rng: np.random.Generator) -> np.ndarray:
        total_seconds = (self.end_ts - self.start_ts).total_seconds()
        offsets = rng.uniform(0, total_seconds, size=n)
        base = np.datetime64(self.start_ts)
        return np.array(
            [base + np.timedelta64(int(o), "s") for o in offsets],
            dtype="datetime64[s]",
        )

    def _make_record(
        self,
        faker: Faker,
        rng: np.random.Generator,
        ts: np.datetime64,
        fraud_type: str,
    ) -> dict[str, object]:
        state = rng.choice(US_STATES)
        product = rng.choice(PRODUCTS)
        employment = rng.choice(EMPLOYMENT)
        channel = rng.choice(CHANNELS)
        full_name = faker.name()
        dob = faker.date_of_birth(minimum_age=18, maximum_age=85)
        ip = faker.ipv4()
        ip_state = str(state)

        email_domain = self._pick_email_domain(rng, fraud_type)
        local = (
            full_name.lower()
            .replace(" ", ".")
            .replace("'", "")
            .replace("-", "")
        )
        email = f"{local}{rng.integers(1, 9999)}@{email_domain}"

        income = float(np.clip(rng.lognormal(mean=10.8, sigma=0.6), 5_000, 750_000))
        deposit = float(np.clip(rng.lognormal(mean=6.5, sigma=1.2), 1.0, 250_000))
        credit_limit = (
            float(np.clip(rng.lognormal(mean=8.0, sigma=0.7), 500, 50_000))
            if product == "credit"
            else 0.0
        )

        # Pattern injection — keep signal observable from features.
        if fraud_type == "synthetic_identity":
            # Throwaway email + oversized deposit + unusual income/deposit ratio.
            deposit = float(rng.uniform(20_000, 200_000))
            income = float(rng.uniform(5_000, 25_000))
        elif fraud_type == "ato_proxy":
            # IP geography mismatches stated state.
            other_states = [s for s in US_STATES if s != state]
            ip_state = str(rng.choice(other_states))
        elif fraud_type == "mule":
            channel = "branch"
            employment = str(rng.choice(["student", "unemployed"]))
            deposit = float(rng.uniform(9_000, 9_999))  # just below CTR threshold

        device_fp = faker.sha1()[:24]
        return {
            "application_id": faker.uuid4(),
            "application_ts": pd.Timestamp(ts).to_pydatetime(),
            "full_name": full_name,
            "dob": dob,
            "ssn_last4": f"{int(rng.integers(0, 10_000)):04d}",
            "email": email,
            "phone": faker.phone_number()[:20],
            "street": faker.street_address(),
            "city": faker.city(),
            "state": str(state),
            "zip": faker.postcode()[:5],
            "channel": str(channel),
            "ip": ip,
            "device_fingerprint": device_fp,
            "user_agent": faker.user_agent(),
            "referral_source": str(rng.choice(["organic", "paid", "referral", "affiliate"])),
            "product": str(product),
            "initial_deposit": deposit,
            "requested_credit_limit": credit_limit,
            "employment_status": str(employment),
            "stated_income": income,
            "ip_state": ip_state,
        }

    @staticmethod
    def _pick_email_domain(rng: np.random.Generator, fraud_type: str) -> str:
        if fraud_type == "synthetic_identity":
            pool, weights = (
                DISPOSABLE_DOMAINS + FREE_DOMAINS,
                [0.6 / len(DISPOSABLE_DOMAINS)] * len(DISPOSABLE_DOMAINS)
                + [0.4 / len(FREE_DOMAINS)] * len(FREE_DOMAINS),
            )
        elif fraud_type == "mule":
            pool, weights = (
                FREE_DOMAINS,
                [1.0 / len(FREE_DOMAINS)] * len(FREE_DOMAINS),
            )
        else:
            pool = FREE_DOMAINS + PAID_DOMAINS
            weights = [0.85 / len(FREE_DOMAINS)] * len(FREE_DOMAINS) + [
                0.15 / len(PAID_DOMAINS)
            ] * len(PAID_DOMAINS)
        return str(rng.choice(pool, p=np.array(weights) / sum(weights)))

    @staticmethod
    def _inject_velocity_rings(
        df: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        """Cluster a subset of ``velocity_ring`` rows under a shared device/IP."""

        ring_mask = df["fraud_type"].to_numpy() == "velocity_ring"
        ring_idx = np.flatnonzero(ring_mask)
        if ring_idx.size < 3:
            df["apps_from_device_24h"] = 1
            df["apps_from_ip_24h"] = 1
            return df

        n_rings = max(1, ring_idx.size // 5)
        chunks: Iterable[np.ndarray] = np.array_split(rng.permutation(ring_idx), n_rings)
        device_count = np.ones(len(df), dtype=int)
        ip_count = np.ones(len(df), dtype=int)
        for chunk in chunks:
            if chunk.size == 0:
                continue
            shared_device = df.iloc[chunk[0]]["device_fingerprint"]
            shared_ip = df.iloc[chunk[0]]["ip"]
            df.loc[chunk, "device_fingerprint"] = shared_device
            df.loc[chunk, "ip"] = shared_ip
            device_count[chunk] = int(chunk.size)
            ip_count[chunk] = int(chunk.size)
        df["apps_from_device_24h"] = device_count
        df["apps_from_ip_24h"] = ip_count
        return df


def generate(
    n_rows: int = 50_000,
    fraud_rate: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    """Convenience wrapper around :class:`SyntheticOnboardingGenerator`."""

    return SyntheticOnboardingGenerator(
        n_rows=n_rows, fraud_rate=fraud_rate, seed=seed
    ).generate()
