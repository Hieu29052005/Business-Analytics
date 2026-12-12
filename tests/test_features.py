"""Tests for Module 4 — feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL, NON_FEATURE_COLUMNS, TARGET
from src.features import (
    build_behavior_features,
    build_model_dataset,
    write_feature_summary,
)


def test_behavior_features_one_row_per_customer(cleaned_sample):
    base, tables = cleaned_sample
    behavior = build_behavior_features(tables)

    assert behavior[ID_COL].is_unique
    assert set(behavior[ID_COL]) == set(base[ID_COL])
    assert behavior.select_dtypes(include=[np.number]).isna().sum().sum() == 0


def test_trend_features_have_expected_sign(cleaned_sample):
    _, tables = cleaned_sample
    behavior = build_behavior_features(tables).set_index(ID_COL)

    # Slopes must be finite for every customer with at least 3 months.
    n_months = tables["transactions"]["month_index"].nunique()
    assert n_months >= 3
    assert np.isfinite(behavior["txn_count_slope"]).all()
    assert np.isfinite(behavior["login_slope"]).all()

    # A declining transaction ratio cannot be above the previous-period ratio.
    declining = behavior["frequency_ratio_3m"] < 0.80
    assert behavior.loc[declining, "declining_txn_flag"].eq(1).all()


def test_channel_entropy_is_normalised(cleaned_sample):
    _, tables = cleaned_sample
    behavior = build_behavior_features(tables)
    assert behavior["channel_entropy"].between(0, 1 + 1e-9).all()
    assert (behavior["digital_share"] >= 0).all()
    assert (behavior["digital_share"] <= 1 + 1e-9).all()


def test_model_dataset_has_no_leakage_or_ids(cleaned_sample):
    base, tables = cleaned_sample
    behavior = build_behavior_features(tables)
    dataset = build_model_dataset(base, behavior)

    assert TARGET in dataset.columns
    assert dataset[TARGET].isin([0, 1]).all()
    # customer_id is kept for lookup, but never used as a feature.
    assert ID_COL in dataset.columns
    for column in NON_FEATURE_COLUMNS:
        if column == ID_COL:
            continue
        assert column not in dataset.columns, f"{column} must not be a feature"
    assert "age_group" not in dataset.columns
    assert len(dataset) == len(base)
    assert dataset[ID_COL].is_unique


def test_derived_ratios_are_finite(cleaned_sample):
    base, tables = cleaned_sample
    dataset = build_model_dataset(base, build_behavior_features(tables))

    for column in ["balance_to_salary", "products_per_tenure", "salary_per_product", "tenure_age_ratio"]:
        assert np.isfinite(dataset[column]).all(), f"{column} contains inf/NaN"
        assert (dataset[column] >= 0).all()


def test_feature_summary_report_is_written(cleaned_sample, tmp_path):
    base, tables = cleaned_sample
    dataset = build_model_dataset(base, build_behavior_features(tables))
    output = tmp_path / "feature_summary.md"
    figures = tmp_path / "figures"

    write_feature_summary(dataset, output_path=output, figures_dir=figures)

    text = output.read_text(encoding="utf-8")
    assert "# Feature Summary" in text
    assert "Leakage guardrail" in text
    assert (figures / "feature_mutual_information.png").exists()
