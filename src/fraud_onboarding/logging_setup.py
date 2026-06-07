"""Structured JSON logging configuration."""

from __future__ import annotations

import logging
import sys

from pythonjsonlogger import jsonlogger


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for JSON output. Idempotent."""

    root = logging.getLogger()
    if getattr(root, "_fraud_onboarding_configured", False):
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"asctime": "ts", "levelname": "level"},
    )
    handler.setFormatter(formatter)
    root.handlers = [handler]
    root.setLevel(level)
    root._fraud_onboarding_configured = True  # type: ignore[attr-defined]

    for noisy in ("uvicorn.access", "mlflow", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
