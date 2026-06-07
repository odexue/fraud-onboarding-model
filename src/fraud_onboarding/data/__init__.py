"""Data generation and splitting."""

from fraud_onboarding.data.generator import SyntheticOnboardingGenerator, generate
from fraud_onboarding.data.splits import temporal_split

__all__ = ["SyntheticOnboardingGenerator", "generate", "temporal_split"]
