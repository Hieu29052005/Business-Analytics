"""Small shared helpers used across the pipeline."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a consistent console logger for CLI runs."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    )
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def _json_default(value: Any) -> Any:
    """Serialise NumPy scalars as native Python values instead of strings."""
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_divide(numerator: pd.Series | np.ndarray, denominator: pd.Series | np.ndarray) -> pd.Series:
    """Element-wise division that returns 0 where the denominator is 0/NaN."""
    num = pd.Series(numerator)
    den = pd.Series(denominator).replace(0, np.nan)
    return (num / den).fillna(0.0)


def format_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns to snake_case without touching the data itself."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.replace(r"(?<!^)(?=[A-Z])", "_", regex=True)
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.lower()
    )
    return df


def describe_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compact profile used in logs and reports."""
    return {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
