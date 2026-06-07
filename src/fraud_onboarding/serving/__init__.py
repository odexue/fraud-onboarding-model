"""FastAPI inference service."""

from fraud_onboarding.serving.app import app, create_app

__all__ = ["app", "create_app"]
