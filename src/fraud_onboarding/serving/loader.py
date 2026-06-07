"""Load the registered model from MLflow at service startup."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.entities.model_registry import ModelVersion

from fraud_onboarding.config import Settings, get_settings

LOGGER = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    model: Any
    model_name: str
    model_version: str
    review_threshold: float | None
    reject_threshold: float | None


def load_model(settings: Settings | None = None) -> LoadedModel:
    """Load the model carrying the configured alias, plus its threshold tags."""

    settings = settings or get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    model_uri = f"models:/{settings.model_name}@{settings.model_alias}"
    LOGGER.info("loading_model", extra={"uri": model_uri})

    model = mlflow.sklearn.load_model(model_uri)
    mv = _version_for_alias(settings.model_name, settings.model_alias)
    version = mv.version if mv is not None else "unknown"
    review, reject = _read_threshold_tags(mv)

    if settings.review_threshold is not None:
        review = settings.review_threshold
    if settings.reject_threshold is not None:
        reject = settings.reject_threshold

    return LoadedModel(
        model=model,
        model_name=settings.model_name,
        model_version=version,
        review_threshold=review,
        reject_threshold=reject,
    )


def _version_for_alias(model_name: str, alias: str) -> ModelVersion | None:
    client = mlflow.MlflowClient()
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except Exception as exc:  # pragma: no cover - tracking-server side
        LOGGER.warning(
            "model_alias_lookup_failed",
            extra={"alias": alias, "error": str(exc)},
        )
        return None


def _read_threshold_tags(
    mv: ModelVersion | None,
) -> tuple[float | None, float | None]:
    if mv is None:
        return None, None
    tags = mv.tags or {}
    review = float(tags["review_threshold"]) if "review_threshold" in tags else None
    reject = float(tags["reject_threshold"]) if "reject_threshold" in tags else None
    return review, reject
