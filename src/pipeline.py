"""Reusable preprocessing / training pipeline scaffolding.

Module 4 needs a pipeline that can be fitted on the training split and reused
unchanged at inference time.  This module provides that pipeline plus a small
smoke test that proves the engineered features are learnable without leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    FIGURES_DIR,
    ID_COL,
    MODEL_DATASET_PATH,
    PIPELINE_SUMMARY_PATH,
    RANDOM_SEED,
    TARGET,
    TEST_SIZE,
)
from .features import CATEGORICAL_FEATURES
from .utils import get_logger

LOGGER = get_logger(__name__)


def load_model_dataset(path: Path = MODEL_DATASET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Model dataset not found at {path}. Run `python -m src.run_pipeline features` first."
        )
    return pd.read_parquet(path)


def get_feature_columns(dataset: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features), excluding IDs and target."""
    excluded = {ID_COL, TARGET}
    numeric = [
        column
        for column in dataset.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
    categorical = [
        column
        for column in CATEGORICAL_FEATURES
        if column in dataset.columns and column not in excluded
    ]
    return numeric, categorical


def build_preprocessor(scale: str = "standard") -> ColumnTransformer:
    """Build the preprocessing column transformer.

    The transformer is deliberately stateless until ``fit`` is called, so it can
    be embedded in a pipeline and fitted only on the training split.
    """
    scaler = StandardScaler() if scale == "standard" else "passthrough"
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
            ),
        ]
    )

    # Column lists are resolved at fit time from the dataframe passed to fit.
    # ``remainder='drop'`` makes the pipeline ignore IDs and the target.
    from sklearn.compose import make_column_selector

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_include=["object", "category", "string"])),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_ids(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the full (train, test) rows of the one split every module shares."""
    X_train, X_test, _, _ = split_dataset(dataset, test_size=TEST_SIZE, seed=RANDOM_SEED)
    return dataset.loc[X_train.index], dataset.loc[X_test.index]


def build_training_pipeline(
    estimator: Any | None = None,
    use_smote: bool = True,
    scale: str = "standard",
) -> Any:
    """Return a full pipeline: preprocessing -> (optional SMOTE) -> classifier.

    SMOTE is applied *inside* the pipeline, after preprocessing, so it can never
    contaminate the validation/test split when the pipeline is cross-validated.
    """
    if estimator is None:
        estimator = LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=RANDOM_SEED)

    steps: list[tuple[str, Any]] = [("preprocessor", build_preprocessor(scale=scale))]
    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        steps.append(("smote", SMOTE(random_state=RANDOM_SEED, k_neighbors=5)))
        steps.append(("classifier", estimator))
        return ImbPipeline(steps=steps)

    steps.append(("classifier", estimator))
    return Pipeline(steps=steps)


def split_dataset(
    dataset: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split performed *before* any preprocessing."""
    numeric, categorical = get_feature_columns(dataset)
    features = numeric + categorical
    X = dataset[features].copy()
    y = dataset[TARGET].astype(int).copy()
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def run_pipeline_smoke_test(
    dataset: pd.DataFrame,
    output_path: Path = PIPELINE_SUMMARY_PATH,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit a quick logistic baseline to validate the feature pipeline.

    This is a *smoke test*, not the final classification model (Module 5).
    It proves that preprocessing runs end-to-end and the signal is learnable.
    """
    X_train, X_test, y_train, y_test = split_dataset(dataset, test_size=test_size, seed=seed)
    pipeline = build_training_pipeline(use_smote=True)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, probabilities))

    # Permutation importance on the *original* feature columns (pre-encoding),
    # so importances remain interpretable. This is a rough diagnostic, not a
    # substitute for the Module 5 model comparison.
    permutation = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    importance = (
        pd.Series(permutation.importances_mean, index=X_test.columns)
        .sort_values(ascending=False)
        .rename("importance")
    )

    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    numeric, categorical = get_feature_columns(dataset)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top_importance = importance.head(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_importance.index, top_importance.values, color="#2a6f97")
    ax.set_xlabel("Mean ROC-AUC drop when permuted")
    ax.set_title("Permutation importance (logistic smoke test)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_permutation_importance.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Pipeline Summary (Module 4 smoke test)",
        "",
        "This is a **validation smoke test**, not the final Module 5 model. It "
        "confirms that preprocessing, encoding, scaling, SMOTE and a simple "
        "classifier run end-to-end on the engineered features.",
        "",
        "## Data",
        "",
        f"- Rows: **{len(dataset):,}**",
        f"- Features before encoding: **{len(numeric) + len(categorical)}** "
        f"({len(numeric)} numeric, {len(categorical)} categorical)",
        f"- Features after encoding: **{len(feature_names)}**",
        f"- Train rows: **{len(X_train):,}** · Test rows: **{len(X_test):,}**",
        f"- Train churn rate: **{y_train.mean():.2%}** · Test churn rate: **{y_test.mean():.2%}**",
        "",
        "## Smoke-test result",
        "",
        f"- Logistic Regression (with SMOTE): **ROC-AUC = {auc:.3f}**",
        "",
        "## Permutation importance (top 15)",
        "",
        "Computed on the test split with `scoring='roc_auc'` and 5 repeats. "
        "Categorical features are permuted as whole columns before encoding.",
        "",
        "| Rank | Feature | Mean AUC drop |",
        "|---:|---|---:|",
    ]
    for rank, (feature, value) in enumerate(importance.head(15).items(), start=1):
        lines.append(f"| {rank} | `{feature}` | {value:.4f} |")

    lines.extend(
        [
            "",
            "## Leakage controls",
            "",
            "- Train/test split happens before any imputation, scaling or SMOTE.",
            "- SMOTE lives inside the imbalanced-learn pipeline, so it is fitted per fold.",
            f"- `{ID_COL}` is excluded from features; `{TARGET}` is only the label.",
            "- The pipeline object can be serialised and reused at inference time.",
            "",
            "## Feature columns",
            "",
            "### Numeric",
            "",
            ", ".join(f"`{column}`" for column in numeric),
            "",
            "### Categorical",
            "",
            ", ".join(f"`{column}`" for column in categorical),
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Pipeline smoke test ROC-AUC = %.3f", auc)

    return {
        "roc_auc": auc,
        "n_features_before": len(numeric) + len(categorical),
        "n_features_after": len(feature_names),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "top_importance": importance.head(10).round(4).to_dict(),
        "output_path": str(output_path),
    }
