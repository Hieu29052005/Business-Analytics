"""Contract tests for Module 1 — synthetic data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_generation import (
    CHANNELS,
    NO_CHANNEL,
    COMPLAINT_TYPES,
    generate_fallback_base,
    generate_synthetic_data,
)
from src.synthetic_check import consistency_violations
from src.validation import validate_all


def test_generated_data_passes_validation(sample_base, sample_tables):
    report = validate_all(sample_base, sample_tables)
    assert report["ok"] is True
    assert report["summary"]["base_rows"] == len(sample_base)


def test_tables_and_grains(sample_base, sample_tables):
    n = len(sample_base)
    assert set(sample_tables) == {"transactions", "engagement_monthly", "complaints", "channel_usage"}
    assert len(sample_tables["transactions"]) == n * 6
    assert len(sample_tables["engagement_monthly"]) == n * 6
    assert len(sample_tables["complaints"]) == n
    assert len(sample_tables["channel_usage"]) == n

    for table in sample_tables.values():
        assert "customer_id" in table.columns
        assert "exited" not in table.columns, "synthetic tables must never carry the target"


def test_customer_ids_are_consistent(sample_base, sample_tables):
    base_ids = set(sample_base["customer_id"])
    for table in sample_tables.values():
        assert set(table["customer_id"]).issubset(base_ids)


def test_channel_shares_sum_to_one(sample_tables):
    shares = sample_tables["channel_usage"][["pct_atm", "pct_mobile", "pct_branch", "pct_online"]]
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-3)
    assert (shares >= 0).all().all()


def test_business_ranges(sample_tables):
    transactions = sample_tables["transactions"]
    engagement = sample_tables["engagement_monthly"]
    complaints = sample_tables["complaints"]

    assert transactions["txn_count"].between(0, 200).all()
    assert (transactions["txn_amount"] >= 0).all()
    assert set(transactions["dominant_channel"]).issubset({*CHANNELS, NO_CHANNEL})
    assert engagement["app_logins"].between(0, 300).all()
    assert complaints["complaint_count_6m"].between(0, 10).all()
    assert complaints["resolved_rate"].between(0, 1).all()
    assert set(complaints["complaint_type"]).issubset(set(COMPLAINT_TYPES))


def test_generation_is_deterministic(sample_base, sample_tables):
    repeated = generate_synthetic_data(sample_base, n_months=6, seed=123)
    pd.testing.assert_frame_equal(sample_tables["transactions"], repeated["transactions"])
    pd.testing.assert_frame_equal(sample_tables["channel_usage"], repeated["channel_usage"])


def test_fallback_base_shape_and_churn_rate():
    base = generate_fallback_base(n_customers=500, seed=7)
    assert len(base) == 500
    assert base["customer_id"].is_unique
    assert 0.10 <= base["exited"].mean() <= 0.30
    assert base["age"].between(18, 100).all()
    assert (base["balance"] >= 0).all()


def test_simulated_tables_never_contradict_each_other(sample_base):
    tables = generate_synthetic_data(sample_base, n_months=12, seed=5)
    assert set(consistency_violations(sample_base, tables).values()) == {0}
    assert validate_all(sample_base, tables)["ok"]


def test_consistency_check_detects_contradictions(sample_base, sample_tables):
    tables = {name: table.copy() for name, table in sample_tables.items()}
    tables["transactions"].loc[0, "balance_eom"] += 5
    tables["engagement_monthly"]["session_minutes"] = 1.0
    tables["transactions"].loc[tables["transactions"]["month_index"] == 6, "balance_eom"] += 5
    broken = {rule for rule, count in consistency_violations(sample_base, tables).items() if count}
    assert "Latest month-end balance equals the Kaggle balance" in broken


def test_changing_the_label_does_not_change_behaviour(sample_base, sample_tables):
    flipped = sample_base.assign(exited=1 - sample_base["exited"])
    for name, table in generate_synthetic_data(flipped, n_months=6, seed=123).items():
        pd.testing.assert_frame_equal(table, sample_tables[name])
