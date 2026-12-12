"""Tests for the reusable preprocessing / training pipeline."""

from __future__ import annotations

import numpy as np

from src.config import ID_COL, TARGET
from src.pipeline import (
    build_preprocessor,
    build_training_pipeline,
    get_feature_columns,
    run_pipeline_smoke_test,
    split_dataset,
)


def test_feature_columns_exclude_id_and_target(model_dataset):
    numeric, categorical = get_feature_columns(model_dataset)
    assert ID_COL not in numeric
    assert ID_COL not in categorical
    assert TARGET not in numeric
    assert TARGET not in categorical
    assert "geography" in categorical
    assert "age" in numeric


def test_split_is_stratified(model_dataset):
    _, _, y_train, y_test = split_dataset(model_dataset, test_size=0.25, seed=7)
    assert abs(y_train.mean() - y_test.mean()) < 0.05
    assert set(y_train.unique()).issubset({0, 1})


def test_preprocessor_shapes_match(model_dataset):
    import pandas as pd

    numeric, categorical = get_feature_columns(model_dataset)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(model_dataset[numeric + categorical])
    assert transformed.shape[0] == len(model_dataset)
    names = preprocessor.get_feature_names_out()
    assert len(names) == transformed.shape[1]
    assert np.isfinite(transformed).all()


def test_smoke_test_runs_end_to_end(model_dataset, tmp_path):
    output = tmp_path / "pipeline_summary.md"
    result = run_pipeline_smoke_test(model_dataset, output_path=output, test_size=0.2, seed=42)

    assert 0.5 <= result["roc_auc"] <= 1.0
    assert result["train_rows"] > 0
    assert result["test_rows"] > 0
    assert result["n_features_after"] >= result["n_features_before"]
    text = output.read_text(encoding="utf-8")
    assert "ROC-AUC" in text
    assert "Leakage controls" in text


def test_training_pipeline_fits_without_smote(model_dataset):
    X_train, X_test, y_train, y_test = split_dataset(model_dataset, test_size=0.2, seed=1)
    pipeline = build_training_pipeline(use_smote=False)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    assert len(probabilities) == len(X_test)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
