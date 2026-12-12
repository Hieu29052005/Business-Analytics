"""Tests for Module 3 — cleaning and audit logging."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.cleaning import clean_base, clean_synthetic, write_cleaning_log


def _dirty_base(sample_base):
    dirty = sample_base.copy()
    dirty.loc[0, "age"] = 200
    dirty.loc[1, "balance"] = -500
    dirty.loc[2, "gender"] = "Unknown"
    dirty.loc[3, "geography"] = "  france  "
    dirty.loc[4, "exited"] = np.nan
    dirty = pd.concat([dirty, dirty.iloc[[5]]], ignore_index=True)
    return dirty


def test_clean_base_repairs_contract_violations(sample_base):
    dirty = _dirty_base(sample_base)
    cleaned, log = clean_base(dirty)

    assert cleaned["customer_id"].is_unique
    assert cleaned["age"].between(18, 100).all()
    assert (cleaned["balance"] >= 0).all()
    assert set(cleaned["gender"].unique()).issubset({"Male", "Female"})
    assert set(cleaned["geography"].unique()).issubset({"France", "Germany", "Spain"})
    assert set(cleaned["exited"].unique()).issubset({0, 1})
    assert cleaned.isna().sum().sum() == 0

    assert log["before"]["rows"] == len(dirty)
    assert log["after"]["rows"] == len(cleaned)
    assert len(log["steps"]) >= 5
    assert any(step["step"] == "drop_duplicate_customers" for step in log["steps"])
    assert log["imputation_counts"]["age"] >= 1


def test_clean_synthetic_clips_and_renormalises(sample_tables):
    tables = {name: table.copy() for name, table in sample_tables.items()}
    tables["transactions"].loc[0, "txn_count"] = 999
    tables["channel_usage"].loc[0, ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]] = [2.0, -1.0, 0.5, 0.5]

    cleaned, logs = clean_synthetic(tables, set(tables["complaints"]["customer_id"]))

    assert cleaned["transactions"]["txn_count"].between(0, 200).all()
    shares = cleaned["channel_usage"][["pct_atm", "pct_mobile", "pct_branch", "pct_online"]]
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-3)
    assert (shares >= 0).all().all()
    assert set(logs) == {"transactions", "engagement_monthly", "complaints", "channel_usage"}


def test_cleaning_log_is_written(sample_base, sample_tables, tmp_path):
    cleaned, base_log = clean_base(_dirty_base(sample_base))
    _, synthetic_logs = clean_synthetic(sample_tables, set(cleaned["customer_id"]))
    path = tmp_path / "cleaning_log.md"
    write_cleaning_log(base_log, synthetic_logs, path=path)

    text = path.read_text(encoding="utf-8")
    assert "# Cleaning Log" in text
    assert "drop_duplicate_customers" in text
    assert "Synthetic tables" in text
