"""FastAPI scoring service tests with a mock model loader."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from fastapi.testclient import TestClient

from fraud_onboarding.config import get_settings
from fraud_onboarding.serving.app import create_app


@pytest.fixture()
def client(settings_no_mlflow, loaded_model_factory) -> TestClient:
    app = create_app(settings=get_settings(), model_loader=loaded_model_factory)
    with TestClient(app) as c:
        yield c


def _payload() -> dict:
    return {
        "application_id": "test-app-1",
        "application_ts": datetime(2026, 1, 1, 12, 0, 0).isoformat(),
        "full_name": "Test User",
        "dob": date(1990, 5, 1).isoformat(),
        "ssn_last4": "1234",
        "email": "test.user@gmail.com",
        "phone": "+1-202-555-0143",
        "street": "1 Main St",
        "city": "Springfield",
        "state": "IL",
        "zip": "62704",
        "channel": "web",
        "ip": "192.0.2.10",
        "device_fingerprint": "abcd1234efgh5678",
        "user_agent": "pytest",
        "referral_source": "organic",
        "product": "checking",
        "initial_deposit": 500.0,
        "requested_credit_limit": 0.0,
        "employment_status": "employed",
        "stated_income": 65000.0,
        "ip_state": "IL",
    }


def test_health_no_auth(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ready_after_load(client: TestClient) -> None:
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is True
    assert body["model_name"] == "fraud_onboarding_test"


def test_score_requires_bearer(client: TestClient) -> None:
    resp = client.post("/score", json=_payload())
    assert resp.status_code == 401


def test_score_rejects_bad_token(client: TestClient) -> None:
    resp = client.post(
        "/score",
        json=_payload(),
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert resp.status_code == 401


def test_score_returns_decision(client: TestClient) -> None:
    resp = client.post(
        "/score",
        json=_payload(),
        headers={"Authorization": "Bearer test-token"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["decision"] in {"approve", "review", "reject"}
    assert body["application_id"] == "test-app-1"
    assert body["model_version"] == "1"


def test_batch_score_works(client: TestClient) -> None:
    p2 = _payload()
    p2["application_id"] = "test-app-2"
    resp = client.post(
        "/batch-score",
        json={"applications": [_payload(), p2]},
        headers={"Authorization": "Bearer test-token"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 2
    assert {r["application_id"] for r in body["results"]} == {"test-app-1", "test-app-2"}


def test_reload_model_requires_bearer(client: TestClient) -> None:
    resp = client.post("/reload-model")
    assert resp.status_code == 401


def test_reload_model_success(client: TestClient) -> None:
    resp = client.post(
        "/reload-model",
        headers={"Authorization": "Bearer test-token"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model_loaded"] is True
    assert body["model_name"] == "fraud_onboarding_test"
    assert body["model_version"] == "1"


def test_reload_recovers_from_failed_startup(
    settings_no_mlflow, loaded_model_factory
) -> None:
    calls = {"n": 0}

    def flaky_loader(s):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("registry empty")
        return loaded_model_factory(s)

    app = create_app(settings=get_settings(), model_loader=flaky_loader)
    with TestClient(app) as c:
        assert c.get("/ready").status_code == 503
        assert (
            c.post(
                "/score",
                json=_payload(),
                headers={"Authorization": "Bearer test-token"},
            ).status_code
            == 503
        )
        resp = c.post(
            "/reload-model", headers={"Authorization": "Bearer test-token"}
        )
        assert resp.status_code == 200, resp.text
        assert (
            c.post(
                "/score",
                json=_payload(),
                headers={"Authorization": "Bearer test-token"},
            ).status_code
            == 200
        )


def test_reload_failure_returns_503_and_preserves_state(
    settings_no_mlflow, loaded_model_factory
) -> None:
    state = {"fail": False}

    def toggle_loader(s):
        if state["fail"]:
            raise RuntimeError("transient mlflow error")
        return loaded_model_factory(s)

    app = create_app(settings=get_settings(), model_loader=toggle_loader)
    with TestClient(app) as c:
        assert c.get("/ready").status_code == 200
        state["fail"] = True
        resp = c.post(
            "/reload-model", headers={"Authorization": "Bearer test-token"}
        )
        assert resp.status_code == 503
        assert (
            c.post(
                "/score",
                json=_payload(),
                headers={"Authorization": "Bearer test-token"},
            ).status_code
            == 200
        )


def test_score_trace_id_null_when_tracing_disabled(client: TestClient) -> None:
    resp = client.post(
        "/score",
        json=_payload(),
        headers={"Authorization": "Bearer test-token"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["trace_id"] is None


def test_score_returns_trace_id_when_tracing_enabled(
    tmp_path, monkeypatch, loaded_model_factory
) -> None:
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("API_BEARER_TOKEN", "test-token")
    monkeypatch.setenv("TRACING_ENABLED", "true")
    get_settings.cache_clear()

    app = create_app(settings=get_settings(), model_loader=loaded_model_factory)
    with TestClient(app) as c:
        resp = c.post(
            "/score",
            json=_payload(),
            headers={"Authorization": "Bearer test-token"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        trace_id = body["trace_id"]
        assert trace_id is not None

        trace = mlflow.get_trace(trace_id)
        tags = trace.info.tags or {}
        assert tags["decision"] == body["decision"]
        # Only the hashed application id is on the trace, never the raw id / PII.
        assert "application_id_hash" in tags
        assert tags["application_id_hash"] != _payload()["application_id"]

    get_settings.cache_clear()


def test_metrics_endpoint(client: TestClient) -> None:
    client.post(
        "/score",
        json=_payload(),
        headers={"Authorization": "Bearer test-token"},
    )
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "fraud_score_requests_total" in resp.text
