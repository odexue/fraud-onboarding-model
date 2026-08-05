"""MLflow tracing for scoring requests.

Each scored application is emitted as an MLflow trace so a human fraud analyst
can open it in the MLflow UI and attach a verdict as a feedback assessment. See
the "Leaving human feedback in the MLflow UI" section of the README.

Tracing must never break or slow down scoring: every call here is best-effort
and returns ``None`` instead of raising if the tracking backend is unreachable.
Only the hashed application id is ever written to a trace — no raw PII.
"""

from __future__ import annotations

import logging

import mlflow

from fraud_onboarding.config import Settings

LOGGER = logging.getLogger(__name__)


def configure_tracing(settings: Settings) -> None:
    """Point tracing at the configured tracking server and experiment.

    Called once at service startup so scoring traces land in the same
    experiment the analyst browses in the MLflow UI.
    """

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    LOGGER.info(
        "tracing_configured",
        extra={
            "tracking_uri": settings.mlflow_tracking_uri,
            "experiment": settings.mlflow_experiment_name,
        },
    )


def emit_score_trace(
    *,
    application_id_hash: str,
    risk_score: float,
    decision: str,
    model_name: str,
    model_version: str,
) -> str | None:
    """Emit one MLflow trace for a scored application and return its trace id.

    The trace carries filterable tags (``decision``, ``model_name``,
    ``model_version``, ``application_id_hash``, ``risk_score``) so a reviewer can
    locate it in the MLflow UI. Returns ``None`` if tracing fails for any reason
    so the caller can degrade gracefully without failing the request.
    """

    try:
        with mlflow.start_span(name="score") as span:
            span.set_inputs({"application_id_hash": application_id_hash})
            span.set_outputs({"risk_score": risk_score, "decision": decision})
            mlflow.update_current_trace(
                tags={
                    "decision": decision,
                    "model_name": model_name,
                    "model_version": model_version,
                    "application_id_hash": application_id_hash,
                    "risk_score": f"{risk_score:.6f}",
                }
            )
            return span.trace_id
    except Exception:  # pragma: no cover - tracing is best-effort
        LOGGER.warning("score_trace_failed", exc_info=True)
        return None
