"""End-to-end training entrypoint with MLflow logging and model registration."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.data
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV

try:  # sklearn >= 1.6
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - older sklearn fallback
    FrozenEstimator = None

from fraud_onboarding.config import get_settings
from fraud_onboarding.data.splits import Split, temporal_split
from fraud_onboarding.models.baseline import build_baseline
from fraud_onboarding.models.xgboost_model import build_xgboost
from fraud_onboarding.training.evaluate import EvaluationResult, evaluate, fairness_slice_table
from fraud_onboarding.training.threshold import DecisionThresholds, pick_thresholds

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainResult:
    run_id: str
    model_version: str | None
    baseline_metrics: dict[str, float]
    xgboost_metrics: dict[str, float]
    thresholds: DecisionThresholds


def _to_xy(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, np.ndarray]:
    y = df[label_col].astype(int).to_numpy()
    x = df.drop(columns=[label_col])
    return x, y


def _calibrate(
    estimator: BaseEstimator,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> CalibratedClassifierCV:
    """Isotonic-calibrate a pre-fit estimator using the validation set.

    sklearn 1.6 introduced :class:`~sklearn.frozen.FrozenEstimator` as the
    replacement for ``cv='prefit'``; we use it when available and fall back to
    the deprecated path on older sklearn.
    """

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        if FrozenEstimator is not None:
            calibrated = CalibratedClassifierCV(
                FrozenEstimator(estimator), method="isotonic"
            )
        else:  # pragma: no cover
            calibrated = CalibratedClassifierCV(
                estimator, method="isotonic", cv="prefit"
            )
        calibrated.fit(x_val, y_val)
    return calibrated


def _write_model_card(
    path: Path,
    *,
    baseline_metrics: dict[str, float],
    xgb_metrics: dict[str, float],
    thresholds: DecisionThresholds,
    n_train: int,
    n_val: int,
    n_test: int,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# Model Card: fraud_onboarding",
                "",
                "## Intended use",
                "Real-time scoring of retail-bank customer onboarding applications.",
                "Outputs a calibrated risk score and one of {approve, review, reject}.",
                "",
                "## Training data",
                f"- Train rows: {n_train:,}",
                f"- Validation rows: {n_val:,}",
                f"- Test rows: {n_test:,}",
                "",
                "## Metrics (test set, calibrated XGBoost)",
                "",
                *(f"- **{k}**: {v:.4f}" for k, v in sorted(xgb_metrics.items())),
                "",
                "## Baseline (logistic regression) metrics",
                "",
                *(f"- **{k}**: {v:.4f}" for k, v in sorted(baseline_metrics.items())),
                "",
                "## Decision thresholds",
                f"- review: {thresholds.review:.4f}",
                f"- reject: {thresholds.reject:.4f}",
                "- expected cost per application: "
                f"{thresholds.expected_cost_per_application:.4f}",
                "",
                "## Limitations",
                "- Trained on synthetic onboarding data.",
                "- Calibration assumes the validation distribution matches production.",
                "- Fairness slices on `channel` and `state` are reported alongside; review before promotion.",
                "",
            ]
        )
    )


def train_from_dataframe(
    df: pd.DataFrame,
    *,
    label_col: str = "is_fraud",
    register_model: bool = True,
    log_to_mlflow: bool = True,
    extra_drop_cols: tuple[str, ...] = ("fraud_type",),
    data_source: Path | None = None,
) -> TrainResult:
    """Train baseline + XGBoost, calibrate, evaluate, log, and register.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``application_ts`` (for temporal split) and ``label_col``.
    register_model : bool
        If True, register the calibrated XGBoost model in the MLflow registry.
    log_to_mlflow : bool
        If False, skip the MLflow run entirely (used by unit tests).
    extra_drop_cols : tuple
        Columns to drop before training (e.g. the ``fraud_type`` label leak).
    data_source : Path | None
        If provided, the file is copied into the MLflow run's ``dataset/``
        artifact folder for full byte-level reproducibility, and its size
        and sha256 are recorded as params/tags.
    """

    if label_col not in df.columns:
        raise KeyError(f"label column {label_col!r} not in dataframe")

    settings = get_settings()
    split: Split = temporal_split(df)
    drop = [c for c in extra_drop_cols if c in df.columns]

    x_train, y_train = _to_xy(split.train.drop(columns=drop), label_col)
    x_val, y_val = _to_xy(split.val.drop(columns=drop), label_col)
    x_test, y_test = _to_xy(split.test.drop(columns=drop), label_col)
    test_df_for_slices = split.test.reset_index(drop=True)

    LOGGER.info(
        "training_start",
        extra={
            "n_train": len(y_train),
            "n_val": len(y_val),
            "n_test": len(y_test),
            "train_positive_rate": float(y_train.mean()),
        },
    )

    baseline = build_baseline()
    baseline.fit(x_train, y_train)
    baseline_scores = baseline.predict_proba(x_test)[:, 1]

    xgb = build_xgboost(y_train=y_train)
    xgb.fit(x_train, y_train)
    calibrated = _calibrate(xgb, x_val, y_val)

    val_scores = calibrated.predict_proba(x_val)[:, 1]
    test_scores = calibrated.predict_proba(x_test)[:, 1]

    thresholds = pick_thresholds(
        y_val,
        val_scores,
        cost_fn=settings.cost_fn,
        cost_fp_review=settings.cost_fp_review,
        cost_fp_reject=settings.cost_fp_reject,
    )

    artifact_dir = Path(tempfile.mkdtemp(prefix="fraud_onboarding_"))

    baseline_eval: EvaluationResult = evaluate(
        y_test, baseline_scores, out_dir=artifact_dir, prefix="test_baseline"
    )
    xgb_eval: EvaluationResult = evaluate(
        y_test, test_scores, out_dir=artifact_dir, prefix="test_xgb"
    )
    val_eval: EvaluationResult = evaluate(
        y_val, val_scores, out_dir=artifact_dir, prefix="val_xgb"
    )

    fairness_df = fairness_slice_table(test_df_for_slices, y_test, test_scores)
    fairness_path = artifact_dir / "fairness_slices.csv"
    fairness_df.to_csv(fairness_path, index=False)

    model_card_path = artifact_dir / "MODEL_CARD.md"
    _write_model_card(
        model_card_path,
        baseline_metrics=baseline_eval.metrics,
        xgb_metrics=xgb_eval.metrics,
        thresholds=thresholds,
        n_train=len(y_train),
        n_val=len(y_val),
        n_test=len(y_test),
    )

    if not log_to_mlflow:
        LOGGER.info("skipping_mlflow_logging")
        return TrainResult(
            run_id="local",
            model_version=None,
            baseline_metrics=baseline_eval.metrics,
            xgboost_metrics={**val_eval.metrics, **xgb_eval.metrics},
            thresholds=thresholds,
        )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run() as run:
        params: dict[str, Any] = {
            "n_train": len(y_train),
            "n_val": len(y_val),
            "n_test": len(y_test),
            "label_col": label_col,
            "train_positive_rate": float(y_train.mean()),
            "calibration": "isotonic_prefit",
            "cost_fn": settings.cost_fn,
            "cost_fp_review": settings.cost_fp_review,
            "cost_fp_reject": settings.cost_fp_reject,
        }
        xgb_params = xgb.named_steps["clf"].get_params(deep=False)
        for k in (
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "scale_pos_weight",
        ):
            params[f"xgb_{k}"] = xgb_params.get(k)
        if data_source is not None and data_source.exists():
            params["dataset_bytes"] = data_source.stat().st_size
            params["dataset_sha256"] = hashlib.sha256(
                data_source.read_bytes()
            ).hexdigest()
        mlflow.log_params(params)

        if data_source is not None and data_source.exists():
            mlflow.log_artifact(str(data_source), artifact_path="dataset")
            mlflow.set_tag("dataset.source_path", str(data_source))
            mlflow.set_tag("dataset.filename", data_source.name)

        ds_source = str(data_source) if data_source is not None else "in-memory"
        ds_stem = data_source.stem if data_source is not None else "fraud_onboarding"
        for split_name, x_split, y_split, ctx in (
            ("train", x_train, y_train, "training"),
            ("val", x_val, y_val, "validation"),
            ("test", x_test, y_test, "evaluation"),
        ):
            ds = mlflow.data.from_pandas(
                x_split.assign(**{label_col: y_split}),
                source=ds_source,
                name=f"{ds_stem}-{split_name}",
                targets=label_col,
            )
            mlflow.log_input(ds, context=ctx)

        mlflow.log_metrics(
            {
                **baseline_eval.metrics,
                **xgb_eval.metrics,
                **val_eval.metrics,
                "review_threshold": thresholds.review,
                "reject_threshold": thresholds.reject,
                "expected_cost_per_application": thresholds.expected_cost_per_application,
            }
        )

        for art in [
            *baseline_eval.artifacts.values(),
            *xgb_eval.artifacts.values(),
            *val_eval.artifacts.values(),
            fairness_path,
            model_card_path,
        ]:
            mlflow.log_artifact(str(art))

        thresholds_path = artifact_dir / "thresholds.json"
        thresholds_path.write_text(
            json.dumps(
                {
                    "review": thresholds.review,
                    "reject": thresholds.reject,
                    "expected_cost_per_application": thresholds.expected_cost_per_application,
                },
                indent=2,
            )
        )
        mlflow.log_artifact(str(thresholds_path))

        input_example = x_train.head(2)
        registered_name = settings.model_name if register_model else None
        model_info = mlflow.sklearn.log_model(
            sk_model=calibrated,
            artifact_path="model",
            registered_model_name=registered_name,
            input_example=input_example,
        )

        version: str | None = None
        if register_model and registered_name is not None:
            client = mlflow.MlflowClient()
            version = getattr(model_info, "registered_model_version", None)
            if version is None:
                matches = client.search_model_versions(
                    f"name='{registered_name}' AND run_id='{run.info.run_id}'"
                )
                if matches:
                    version = matches[0].version
            if version is not None:
                version = str(version)
                client.set_registered_model_alias(
                    registered_name, settings.challenger_alias, version
                )
                client.set_model_version_tag(
                    registered_name, version, "review_threshold", str(thresholds.review)
                )
                client.set_model_version_tag(
                    registered_name, version, "reject_threshold", str(thresholds.reject)
                )
                client.set_model_version_tag(
                    registered_name, version, "trained_at_run_id", run.info.run_id
                )

        LOGGER.info(
            "training_complete",
            extra={
                "run_id": run.info.run_id,
                "model_version": version,
                "model_uri": model_info.model_uri,
                "alias": settings.challenger_alias if version is not None else None,
            },
        )
        return TrainResult(
            run_id=run.info.run_id,
            model_version=version,
            baseline_metrics=baseline_eval.metrics,
            xgboost_metrics={**val_eval.metrics, **xgb_eval.metrics},
            thresholds=thresholds,
        )
