"""Kaggle loading, the two validation modes and the cleaning check."""

import numpy as np
import pandas as pd
import pytest

from src.cleaning_check import run_cleaning_check
from src.data_generation import _normalise_base_columns
from src.eda import TENURE_BINS, TENURE_LABELS, _add_bucket, association_tests
from src.validation import DataValidationError, validate_all


def test_required_kaggle_schema_is_accepted():
    kaggle = pd.DataFrame({
        "customer_id": [1, 2], "credit_score": [600, 700], "country": ["France", "Spain"], "gender": ["Male", "Female"],
        "age": [30, 40], "tenure": [1, 2], "balance": [0.0, 5.0], "products_number": [1, 2], "credit_card": [1, 0],
        "active_member": [1, 0], "estimated_salary": [1.0, 2.0], "churn": [0, 1],
    })
    base = _normalise_base_columns(kaggle)
    assert {"geography", "num_of_products", "has_cr_card", "is_active_member", "exited"} <= set(base.columns)
    assert "surname" not in base.columns


def test_raw_validation_reports_but_strict_validation_stops(sample_base, sample_tables):
    broken = sample_base.copy()
    broken["age"] = broken["age"].astype(float)
    broken.loc[broken.index[0], "age"] = 500
    assert validate_all(broken, sample_tables, strict=False)["ok"] is False
    with pytest.raises(DataValidationError):
        validate_all(broken, sample_tables)


def test_cleaning_removes_every_planted_defect(sample_base, sample_tables):
    before = sample_base.copy()
    result = run_cleaning_check(sample_base, sample_tables)
    assert all(check["before"] > 0 for check in result["checks"])
    assert result["remaining"] == 0
    pd.testing.assert_frame_equal(sample_base, before)  # the originals are never touched


def test_tenure_groups_cover_every_year():
    df = pd.DataFrame({"tenure": np.arange(11)})
    groups = _add_bucket(df, "tenure", TENURE_BINS, TENURE_LABELS, "group")["group"].astype(str)
    assert groups.tolist() == ["0-2y"] * 3 + ["3-5y"] * 3 + ["6-10y"] * 5


def test_association_strength_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    churn = rng.integers(0, 2, 2_000)
    df = pd.DataFrame({"exited": churn, "geography": np.where(churn, "A", "B"), "gender": rng.choice(["F", "M"], 2_000)})
    table = association_tests(df).set_index("feature")["cramers_v"]
    assert table["Country"] > 0.95 and table["Gender"] < 0.1
