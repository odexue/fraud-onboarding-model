"""FastAPI app exposing scoring, health, readiness, and metrics endpoints."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Response, status
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

from fraud_onboarding.config import Settings, get_settings
from fraud_onboarding.logging_setup import configure_logging
from fraud_onboarding.schema import (
    BatchScoreRequest,
    BatchScoreResponse,
    Decision,
    HealthResponse,
    OnboardingApplication,
    ReadinessResponse,
    ReasonCode,
    ScoreResponse,
)
from fraud_onboarding.serving.auth import require_bearer
from fraud_onboarding.serving.loader import LoadedModel, load_model
from fraud_onboarding.serving.tracing import configure_tracing, emit_score_trace

LOGGER = logging.getLogger("fraud_onboarding.serving")


class _ModelState:
    """Holds the loaded model handle and decision thresholds."""

    def __init__(self) -> None:
        self.loaded: LoadedModel | None = None
        self.review: float = 0.3
        self.reject: float = 0.7
        self.lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.loaded is not None

    def decide(self, score: float) -> Decision:
        if score >= self.reject:
            return Decision.REJECT
        if score >= self.review:
            return Decision.REVIEW
        return Decision.APPROVE


def _build_metrics(registry: CollectorRegistry) -> dict[str, Any]:
    return {
        "request_count": Counter(
            "fraud_score_requests_total",
            "Scoring requests received",
            ["endpoint", "status"],
            registry=registry,
        ),
        "latency": Histogram(
            "fraud_score_latency_seconds",
            "Scoring latency",
            ["endpoint"],
            registry=registry,
        ),
        "score_hist": Histogram(
            "fraud_risk_score",
            "Distribution of risk scores",
            buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0),
            registry=registry,
        ),
        "decision_count": Counter(
            "fraud_decisions_total",
            "Decisions emitted",
            ["decision"],
            registry=registry,
        ),
    }


def _hash_app_id(application_id: str) -> str:
    return hashlib.sha256(application_id.encode("utf-8")).hexdigest()[:16]


def _to_dataframe(apps: list[OnboardingApplication]) -> pd.DataFrame:
    return pd.DataFrame([a.model_dump() for a in apps])


def _reason_codes(
    model: Any, df: pd.DataFrame, top_k: int = 3
) -> list[list[ReasonCode]]:
    """Best-effort reason codes from feature importance.

    Production-grade reason codes would use per-row SHAP; here we return the
    top-K features by global importance scaled by the row's normalized value
    so the response is informative without paying the SHAP cost per request.
    """

    try:
        calibrated_cv = getattr(model, "calibrated_classifiers_", None)
        if not calibrated_cv:
            return [[] for _ in range(len(df))]
        inner = calibrated_cv[0].estimator
        booster = inner.named_steps["clf"]
        preprocess = inner.named_steps["preprocess"]
        features = preprocess.transform(df)
        if hasattr(features, "toarray"):
            features = features.toarray()
        names = list(preprocess.named_steps["columns"].get_feature_names_out())
        importance = booster.feature_importances_
        order = importance.argsort()[::-1][:top_k]
        out: list[list[ReasonCode]] = []
        for row in features:
            codes = [
                ReasonCode(
                    feature=str(names[i]),
                    contribution=float(importance[i] * row[i]),
                )
                for i in order
            ]
            out.append(codes)
        return out
    except Exception:  # pragma: no cover - reason codes are advisory
        LOGGER.warning("reason_code_extraction_failed", exc_info=True)
        return [[] for _ in range(len(df))]


def create_app(
    *,
    settings: Settings | None = None,
    model_loader: Callable[[Settings], LoadedModel] | None = None,
) -> FastAPI:
    """Application factory used by tests and production entrypoints."""

    settings = settings or get_settings()
    configure_logging(settings.log_level)
    state = _ModelState()
    registry = CollectorRegistry()
    metrics = _build_metrics(registry)
    loader = model_loader or (lambda s: load_model(s))

    def _do_load() -> LoadedModel:
        loaded = loader(settings)
        with state.lock:
            state.loaded = loaded
            if loaded.review_threshold is not None:
                state.review = loaded.review_threshold
            if loaded.reject_threshold is not None:
                state.reject = loaded.reject_threshold
        return loaded

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.tracing_enabled:
            try:
                configure_tracing(settings)
            except Exception as exc:  # pragma: no cover - tracing is best-effort
                LOGGER.warning(
                    "tracing_configuration_failed",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
        try:
            loaded = _do_load()
            LOGGER.info(
                "model_loaded",
                extra={
                    "model_name": loaded.model_name,
                    "model_version": loaded.model_version,
                    "review_threshold": state.review,
                    "reject_threshold": state.reject,
                },
            )
        except Exception as exc:
            LOGGER.error("model_load_failed", extra={"error": str(exc)}, exc_info=True)
        yield

    fastapi_app = FastAPI(
        title="Fraud Onboarding Scoring API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = settings
    fastapi_app.state.model_state = state
    fastapi_app.state.metrics = metrics
    fastapi_app.state.registry = registry
    fastapi_app.state.model_loader = loader

    def _ensure_ready() -> _ModelState:
        if not state.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        return state

    def _score_dataframe(df: pd.DataFrame) -> list[ScoreResponse]:
        assert state.loaded is not None  # _ensure_ready guarantees this
        scores = state.loaded.model.predict_proba(df)[:, 1]
        reasons = _reason_codes(state.loaded.model, df)
        responses: list[ScoreResponse] = []
        for i, score_ in enumerate(scores):
            decision = state.decide(float(score_))
            metrics["score_hist"].observe(float(score_))
            metrics["decision_count"].labels(decision=decision.value).inc()
            application_id = str(df.iloc[i]["application_id"])
            trace_id: str | None = None
            if settings.tracing_enabled:
                trace_id = emit_score_trace(
                    application_id_hash=_hash_app_id(application_id),
                    risk_score=float(score_),
                    decision=decision.value,
                    model_name=state.loaded.model_name,
                    model_version=state.loaded.model_version,
                )
            responses.append(
                ScoreResponse(
                    application_id=application_id,
                    risk_score=float(score_),
                    decision=decision,
                    model_name=state.loaded.model_name,
                    model_version=state.loaded.model_version,
                    reason_codes=reasons[i] if i < len(reasons) else [],
                    trace_id=trace_id,
                )
            )
        return responses

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @fastapi_app.get("/ready", response_model=ReadinessResponse)
    def ready() -> ReadinessResponse:
        if state.ready and state.loaded is not None:
            return ReadinessResponse(
                status="ready",
                model_loaded=True,
                model_name=state.loaded.model_name,
                model_version=state.loaded.model_version,
            )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ReadinessResponse(status="not_ready", model_loaded=False).model_dump(),
        )

    @fastapi_app.post(
        "/reload-model",
        response_model=ReadinessResponse,
        dependencies=[Depends(require_bearer)],
    )
    def reload_model() -> ReadinessResponse:
        try:
            loaded = _do_load()
        except Exception as exc:
            LOGGER.error("model_reload_failed", extra={"error": str(exc)}, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model reload failed: {exc}",
            )
        LOGGER.info(
            "model_reloaded",
            extra={
                "model_name": loaded.model_name,
                "model_version": loaded.model_version,
                "review_threshold": state.review,
                "reject_threshold": state.reject,
            },
        )
        return ReadinessResponse(
            status="ready",
            model_loaded=True,
            model_name=loaded.model_name,
            model_version=loaded.model_version,
        )

    @fastapi_app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @fastapi_app.post(
        "/score",
        response_model=ScoreResponse,
        dependencies=[Depends(require_bearer)],
    )
    def score(application: OnboardingApplication) -> ScoreResponse:
        _ensure_ready()
        endpoint = "score"
        start = time.perf_counter()
        try:
            df = _to_dataframe([application])
            result = _score_dataframe(df)[0]
        except HTTPException:
            metrics["request_count"].labels(endpoint=endpoint, status="error").inc()
            raise
        latency = time.perf_counter() - start
        metrics["latency"].labels(endpoint=endpoint).observe(latency)
        metrics["request_count"].labels(endpoint=endpoint, status="ok").inc()
        LOGGER.info(
            "scored",
            extra={
                "application_id_hash": _hash_app_id(application.application_id),
                "risk_score": result.risk_score,
                "decision": result.decision.value,
                "model_version": result.model_version,
                "trace_id": result.trace_id,
                "latency_ms": latency * 1000,
            },
        )
        return result

    @fastapi_app.post(
        "/batch-score",
        response_model=BatchScoreResponse,
        dependencies=[Depends(require_bearer)],
    )
    def batch_score(request: BatchScoreRequest) -> BatchScoreResponse:
        _ensure_ready()
        if len(request.applications) > settings.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"batch size exceeds {settings.max_batch_size}",
            )
        endpoint = "batch_score"
        start = time.perf_counter()
        df = _to_dataframe(request.applications)
        results = _score_dataframe(df)
        latency = time.perf_counter() - start
        metrics["latency"].labels(endpoint=endpoint).observe(latency)
        metrics["request_count"].labels(endpoint=endpoint, status="ok").inc()
        LOGGER.info(
            "batch_scored",
            extra={
                "n": len(results),
                "latency_ms": latency * 1000,
            },
        )
        return BatchScoreResponse(results=results)

    return fastapi_app


app = create_app()
