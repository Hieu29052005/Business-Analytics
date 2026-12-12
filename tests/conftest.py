"""Shared pytest fixtures. Kept small so the suite runs in a few seconds."""

from __future__ import annotations

import pytest

from src.cleaning import clean_base, clean_synthetic
from src.data_generation import generate_fallback_base, generate_synthetic_data
from src.features import build_behavior_features, build_model_dataset


@pytest.fixture(scope="session")
def sample_base():
    return generate_fallback_base(n_customers=600, seed=123)


@pytest.fixture(scope="session")
def sample_tables(sample_base):
    return generate_synthetic_data(sample_base, n_months=6, seed=123)


@pytest.fixture(scope="session")
def cleaned_sample(sample_base, sample_tables):
    base, _ = clean_base(sample_base.copy())
    tables, _ = clean_synthetic(
        {name: table.copy() for name, table in sample_tables.items()},
        set(base["customer_id"]),
    )
    return base, tables


@pytest.fixture(scope="session")
def model_dataset(cleaned_sample):
    base, tables = cleaned_sample
    behavior = build_behavior_features(tables)
    return build_model_dataset(base, behavior)
