"""Tests for the `fraud-onboarding promote` CLI command."""

from __future__ import annotations

import contextlib
from pathlib import Path

import mlflow
import pytest
from typer.testing import CliRunner

from fraud_onboarding.cli import app as cli_app
from fraud_onboarding.config import get_settings


@pytest.fixture()
def mlflow_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Sqlite-backed MLflow tracking + registry rooted in a tmp dir."""

    db = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MODEL_NAME", "fraud_promote_test")
    get_settings.cache_clear()
    mlflow.set_tracking_uri(tracking_uri)
    yield tracking_uri
    get_settings.cache_clear()


def _register_version(name: str, src: Path) -> str:
    client = mlflow.MlflowClient()
    with contextlib.suppress(mlflow.exceptions.MlflowException):
        client.create_registered_model(name)
    mv = client.create_model_version(name=name, source=str(src), run_id=None)
    return mv.version


def test_promote_first_challenger_becomes_champion(
    mlflow_registry: str, tmp_path: Path
) -> None:
    name = "fraud_promote_test"
    src = tmp_path / "fake_model"
    src.mkdir()
    v1 = _register_version(name, src)
    v2 = _register_version(name, src)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "challenger", v2)

    result = CliRunner().invoke(cli_app, ["promote", "--yes"])
    assert result.exit_code == 0, result.output

    assert client.get_model_version_by_alias(name, "champion").version == v2
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, "previous")
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, "challenger")
    assert v1 != v2  # sanity


def test_promote_rotates_existing_champion_to_previous(
    mlflow_registry: str, tmp_path: Path
) -> None:
    name = "fraud_promote_test"
    src = tmp_path / "fake_model"
    src.mkdir()
    v1 = _register_version(name, src)
    v2 = _register_version(name, src)
    v3 = _register_version(name, src)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "champion", v2)
    client.set_registered_model_alias(name, "challenger", v3)

    result = CliRunner().invoke(cli_app, ["promote", "--yes"])
    assert result.exit_code == 0, result.output

    assert client.get_model_version_by_alias(name, "champion").version == v3
    assert client.get_model_version_by_alias(name, "previous").version == v2
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, "challenger")
    assert v1  # sanity


def test_promote_explicit_version_no_challenger_required(
    mlflow_registry: str, tmp_path: Path
) -> None:
    name = "fraud_promote_test"
    src = tmp_path / "fake_model"
    src.mkdir()
    v1 = _register_version(name, src)
    client = mlflow.MlflowClient()

    result = CliRunner().invoke(cli_app, ["promote", "--version", v1, "--yes"])
    assert result.exit_code == 0, result.output

    assert client.get_model_version_by_alias(name, "champion").version == v1


def test_promote_no_challenger_and_no_version_errors(
    mlflow_registry: str, tmp_path: Path
) -> None:
    name = "fraud_promote_test"
    src = tmp_path / "fake_model"
    src.mkdir()
    _register_version(name, src)

    result = CliRunner().invoke(cli_app, ["promote", "--yes"])
    assert result.exit_code != 0
    assert "challenger" in result.output.lower()
