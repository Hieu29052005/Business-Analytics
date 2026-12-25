"""Schema, range and join validation for base + synthetic data.

The goal is to fail loudly *before* a notebook or model consumes bad data.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .config import BASE_NUMERIC_FEATURES, ID_COL, TARGET, VALID_RANGES
from .data_generation import (
    BASE_REQUIRED_COLUMNS,
    CHANNELS,
    NO_CHANNEL,
    COMPLAINT_TYPES,
    GEOGRAPHIES,
)
from .utils import get_logger

LOGGER = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when a hard data contract is violated."""


def _check_range(
    df: pd.DataFrame,
    column: str,
    low: float,
    high: float,
    errors: list[str],
    table: str,
) -> None:
    if column not in df.columns:
        errors.append(f"{table}.{column} is missing")
        return
    series = pd.to_numeric(df[column], errors="coerce")
    invalid = series.notna() & ((series < low) | (series > high))
    if invalid.any():
        errors.append(
            f"{table}.{column}: {int(invalid.sum())} values outside [{low}, {high}] "
            f"(min={series.min()}, max={series.max()})"
        )


def validate_base(base: pd.DataFrame) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    missing = [column for column in BASE_REQUIRED_COLUMNS if column not in base.columns]
    if missing:
        errors.append(f"base is missing required columns: {missing}")
        return errors, warnings

    if base[ID_COL].duplicated().any():
        errors.append(f"base.{ID_COL} has {int(base[ID_COL].duplicated().sum())} duplicates")
    if base[ID_COL].isna().any():
        errors.append(f"base.{ID_COL} contains nulls")

    for column, (low, high) in VALID_RANGES.items():
        _check_range(base, column, low, high, errors, "base")

    if not set(base["geography"].dropna().unique()).issubset(set(GEOGRAPHIES)):
        errors.append(f"base.geography has unexpected values: {base['geography'].unique()}")
    if not set(base["gender"].dropna().unique()).issubset({"Male", "Female"}):
        errors.append(f"base.gender has unexpected values: {base['gender'].unique()}")

    if set(base[TARGET].dropna().unique()) - {0, 1}:
        errors.append(f"base.{TARGET} must be binary")
    churn_rate = float(base[TARGET].mean())
    if not 0.02 <= churn_rate <= 0.60:
        warnings.append(f"base churn rate {churn_rate:.2%} looks unusual (expected 2%-60%)")

    for column in BASE_NUMERIC_FEATURES:
        if base[column].isna().mean() > 0.30:
            warnings.append(f"base.{column} has >30% missing values")

    return errors, warnings


def validate_synthetic(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    expected_tables = {"transactions", "engagement_monthly", "complaints", "channel_usage"}
    missing_tables = expected_tables - set(tables)
    if missing_tables:
        errors.append(f"missing synthetic tables: {sorted(missing_tables)}")
        return errors, warnings

    base_ids = set(base[ID_COL])
    n_customers = len(base)

    transactions = tables["transactions"]
    engagement = tables["engagement_monthly"]
    complaints = tables["complaints"]
    channels = tables["channel_usage"]

    if transactions[ID_COL].nunique() != n_customers:
        errors.append("transactions does not cover every base customer")
    if engagement[ID_COL].nunique() != n_customers:
        errors.append("engagement_monthly does not cover every base customer")
    if set(complaints[ID_COL]) != base_ids:
        errors.append("complaints customer_id set does not match base")
    if set(channels[ID_COL]) != base_ids:
        errors.append("channel_usage customer_id set does not match base")
    if not set(transactions[ID_COL]).issubset(base_ids):
        errors.append("transactions contains customer_id values not in base")

    # New customers (tenure 0) have a shorter history, but nobody has gaps or repeated months.
    n_months = int(transactions["month_index"].nunique())
    for name, table in (("transactions", transactions), ("engagement_monthly", engagement)):
        if table.duplicated([ID_COL, "month_index"]).any():
            errors.append(f"{name} has repeated customer-months")
        span = table.groupby(ID_COL)["month_index"].agg(["min", "max", "nunique"])
        if (span["max"] - span["min"] + 1 != span["nunique"]).any():
            errors.append(f"{name} has gaps in the months of a customer")
        if (span["max"] != table["month_index"].max()).any():
            errors.append(f"{name} has customers without the latest month")

    _check_range(transactions, "txn_count", 0, 200, errors, "transactions")
    _check_range(transactions, "txn_amount", 0, 500_000, errors, "transactions")
    _check_range(transactions, "avg_txn_value", 0, 50_000, errors, "transactions")
    _check_range(transactions, "balance_eom", 0, 1_000_000, errors, "transactions")
    if not set(transactions["dominant_channel"].unique()).issubset({*CHANNELS, NO_CHANNEL}):
        errors.append("transactions.dominant_channel has unexpected values")

    _check_range(engagement, "app_logins", 0, 300, errors, "engagement_monthly")
    _check_range(engagement, "session_minutes", 0, 1_000, errors, "engagement_monthly")
    if set(engagement["push_opt_in"].dropna().unique()) - {0, 1}:
        errors.append("engagement_monthly.push_opt_in must be binary")

    _check_range(complaints, "complaint_count_6m", 0, 10, errors, "complaints")
    _check_range(complaints, "resolved_rate", 0, 1, errors, "complaints")
    _check_range(complaints, "avg_resolution_days", 0, 30, errors, "complaints")
    if not set(complaints["complaint_type"].unique()).issubset(set(COMPLAINT_TYPES)):
        errors.append("complaints.complaint_type has unexpected values")

    share_columns = ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]
    for column in share_columns:
        _check_range(channels, column, 0, 1, errors, "channel_usage")
    share_sum = channels[share_columns].sum(axis=1)
    if not np.allclose(share_sum, 1.0, atol=1e-3):
        errors.append(
            "channel_usage shares do not sum to 1 "
            f"(min={share_sum.min():.4f}, max={share_sum.max():.4f})"
        )

    if n_months < 3:
        warnings.append("fewer than 3 months of transactions: trend features may be weak")

    return errors, warnings


def validate_all(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    strict: bool = True,
) -> dict[str, Any]:
    """Validate every table.

    ``strict=False`` only reports problems. It is used on raw data, where
    repairing violations is the job of ``cleaning.py``. The cleaned data is
    always validated with ``strict=True``.
    """
    base_errors, base_warnings = validate_base(base)
    synthetic_errors, synthetic_warnings = validate_synthetic(base, tables)
    report = {
        "ok": not (base_errors or synthetic_errors),
        "base": {"errors": base_errors, "warnings": base_warnings},
        "synthetic": {"errors": synthetic_errors, "warnings": synthetic_warnings},
        "summary": {
            "base_rows": int(len(base)),
            "tables": {name: int(len(df)) for name, df in tables.items()},
        },
    }

    for message in base_errors + synthetic_errors:
        LOGGER.log(logging.ERROR if strict else logging.WARNING, "VALIDATION: %s", message)
    for message in base_warnings + synthetic_warnings:
        LOGGER.warning("VALIDATION: %s", message)

    if not report["ok"] and not strict:
        LOGGER.warning("Raw data has %s issue(s); cleaning will treat them", len(base_errors + synthetic_errors))
        return report
    if not report["ok"]:
        raise DataValidationError("Data validation failed; see errors above.")
    LOGGER.info("Data validation passed")
    return report
