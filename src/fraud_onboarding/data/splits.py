"""Temporal train / validation / test split."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    df: pd.DataFrame,
    ts_col: str = "application_ts",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Split:
    """Split ``df`` chronologically.

    Earliest ``train_frac`` of rows by ``ts_col`` become training, the next
    ``val_frac`` validation, the remainder test. We pick by sorted position so
    the splits are deterministic regardless of duplicate timestamps.
    """

    if ts_col not in df.columns:
        raise KeyError(f"timestamp column {ts_col!r} not in dataframe")
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be strictly less than 1.0")

    sorted_df = df.sort_values(ts_col).reset_index(drop=True)
    n = len(sorted_df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = sorted_df.iloc[:n_train].copy()
    val = sorted_df.iloc[n_train : n_train + n_val].copy()
    test = sorted_df.iloc[n_train + n_val :].copy()
    return Split(train=train, val=val, test=test)
