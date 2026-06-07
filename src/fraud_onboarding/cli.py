"""Typer-based command-line interface for the fraud onboarding model."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import typer

from fraud_onboarding.config import get_settings
from fraud_onboarding.data.generator import SyntheticOnboardingGenerator
from fraud_onboarding.logging_setup import configure_logging
from fraud_onboarding.training.train import train_from_dataframe

app = typer.Typer(
    help="Fraud onboarding model: generate data, train, and score.",
    no_args_is_help=True,
)

LOGGER = logging.getLogger("fraud_onboarding.cli")


@app.callback()
def _bootstrap() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


@app.command("generate-data")
def generate_data(
    rows: int = typer.Option(50_000, "--rows", "-n", min=1, help="Number of records."),
    fraud_rate: float = typer.Option(0.03, "--fraud-rate", help="Target fraud rate."),
    seed: int = typer.Option(42, "--seed", help="RNG seed."),
    out: Path = typer.Option(
        Path("data/raw/onboarding.parquet"),
        "--out",
        "-o",
        help="Output Parquet path.",
    ),
) -> None:
    """Generate a synthetic onboarding-application dataset."""

    out.parent.mkdir(parents=True, exist_ok=True)
    generator = SyntheticOnboardingGenerator(
        n_rows=rows, fraud_rate=fraud_rate, seed=seed
    )
    df = generator.generate()
    df.to_parquet(out, index=False)
    LOGGER.info(
        "generated_dataset",
        extra={
            "rows": len(df),
            "fraud_rate": float(df["is_fraud"].mean()),
            "path": str(out),
        },
    )
    typer.echo(f"Wrote {len(df):,} rows ({df['is_fraud'].mean():.2%} fraud) -> {out}")


@app.command("train")
def train(
    data: Path = typer.Option(
        Path("data/raw/onboarding.parquet"),
        "--data",
        "-d",
        help="Input Parquet/CSV path.",
    ),
    register_model: bool = typer.Option(
        True,
        "--register/--no-register",
        help="Register model in the MLflow Model Registry.",
    ),
) -> None:
    """Train the fraud detection model and log to MLflow."""

    if not data.exists():
        raise typer.BadParameter(f"data file not found: {data}")
    df = _read_table(data)
    result = train_from_dataframe(df, register_model=register_model, data_source=data)
    typer.echo(
        f"run_id={result.run_id} "
        f"model_version={result.model_version or '-'} "
        f"review={result.thresholds.review:.3f} "
        f"reject={result.thresholds.reject:.3f}"
    )


@app.command("score")
def score_cli(
    data: Path = typer.Option(..., "--data", "-d", help="Input CSV/Parquet to score."),
    out: Path = typer.Option(
        Path("scored.parquet"), "--out", "-o", help="Output path for scored records."
    ),
) -> None:
    """Batch-score a file using the registered model."""

    from fraud_onboarding.serving.loader import load_model

    df = _read_table(data)
    loaded = load_model()
    scores = loaded.model.predict_proba(df)[:, 1]
    df_out = df.copy()
    df_out["risk_score"] = scores
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        df_out.to_csv(out, index=False)
    else:
        df_out.to_parquet(out, index=False)
    typer.echo(f"Scored {len(df_out):,} rows -> {out}")


@app.command("promote")
def promote(
    version: str | None = typer.Option(
        None,
        "--version",
        "-v",
        help="Model version to promote to champion. Defaults to the current @challenger.",
    ),
    keep_challenger: bool = typer.Option(
        False,
        "--keep-challenger/--clear-challenger",
        help="Leave the @challenger alias in place after promotion (for canary).",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation."
    ),
) -> None:
    """Promote a model version to @champion, rotating the prior champion to @previous."""

    import mlflow
    from mlflow.exceptions import MlflowException

    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    name = settings.model_name

    def _by_alias(alias: str) -> str | None:
        try:
            return client.get_model_version_by_alias(name, alias).version
        except MlflowException:
            return None

    target = version
    if target is None:
        target = _by_alias(settings.challenger_alias)
        if target is None:
            raise typer.BadParameter(
                f"no version carries @{settings.challenger_alias}; pass --version explicitly"
            )

    current_champion = _by_alias(settings.model_alias)
    current_previous = _by_alias(settings.previous_alias)
    current_challenger = _by_alias(settings.challenger_alias)

    if current_champion == target:
        typer.echo(f"version {target} is already @{settings.model_alias}; nothing to do")
        return

    will_clear_challenger = (
        not keep_challenger and current_challenger == target
    )

    typer.echo(
        f"@{settings.model_alias}: {current_champion or '(none)'} -> {target}  | "
        f"@{settings.previous_alias}: {current_previous or '(none)'} -> "
        f"{current_champion or '(unchanged)'}  | "
        f"@{settings.challenger_alias}: {current_challenger or '(none)'} -> "
        f"{'(cleared)' if will_clear_challenger else (current_challenger or '(none)')}"
    )

    if not yes:
        typer.confirm("apply these alias changes?", abort=True)

    if current_champion is not None:
        client.set_registered_model_alias(
            name, settings.previous_alias, current_champion
        )
    client.set_registered_model_alias(name, settings.model_alias, target)
    if will_clear_challenger:
        client.delete_registered_model_alias(name, settings.challenger_alias)

    LOGGER.info(
        "promoted_model",
        extra={
            "model_name": name,
            "version": target,
            "previous_champion": current_champion,
        },
    )


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, parse_dates=["application_ts"])
    raise typer.BadParameter(f"unsupported file extension: {path.suffix}")


if __name__ == "__main__":  # pragma: no cover
    app()
