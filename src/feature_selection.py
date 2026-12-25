"""Module 4 — feature selection on the training split only.

Three filters run in order:

1. drop (near-)constant columns;
2. for numeric pairs with |Spearman| above 0.90 keep the one that shares more
   information with churn;
3. keep a column only if shuffling it hurts held-out PR-AUC in most folds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from .config import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    FEATURE_SELECTION_PATH,
    METRICS_DIR,
    N_JOBS,
    RANDOM_SEED,
    TARGET,
)
from .pipeline import build_training_pipeline, get_feature_columns, split_ids
from .utils import get_logger, save_json

LOGGER = get_logger(__name__)

MAX_DOMINANT_SHARE = 0.99
MAX_CORRELATION = 0.90
BASE_FEATURES = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES


def _drop_constant(X: pd.DataFrame) -> dict[str, str]:
    reasons = {}
    for column in X.columns:
        share = float(X[column].value_counts(normalize=True, dropna=False).iloc[0])
        if share >= MAX_DOMINANT_SHARE:
            reasons[column] = f"near-constant ({share:.1%} one value)"
    return reasons


def _drop_correlated(X: pd.DataFrame, y: pd.Series, seed: int) -> dict[str, str]:
    numeric = X.select_dtypes(include=np.number)
    information = pd.Series(
        mutual_info_classif(numeric.fillna(numeric.median()), y, random_state=seed), index=numeric.columns
    )
    correlation = numeric.corr(method="spearman").abs()
    kept: list[str] = []
    reasons: dict[str, str] = {}
    # Kaggle columns come first: they are observed, the others are derived or simulated.
    order = sorted(numeric.columns, key=lambda c: (c not in BASE_FEATURES, -information[c]))
    for column in order:
        twin = next((other for other in kept if correlation.loc[column, other] > MAX_CORRELATION), None)
        if twin is None:
            kept.append(column)
        else:
            reasons[column] = f"duplicates `{twin}` (|rho| = {correlation.loc[column, twin]:.2f})"
    return reasons


def _importance(X: pd.DataFrame, y: pd.Series, seed: int, folds: int, repeats: int) -> pd.DataFrame:
    """Permutation importance (PR-AUC) measured on rows the model has not seen."""
    scores = []
    for train, valid in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        model = build_training_pipeline(
            RandomForestClassifier(200, min_samples_leaf=5, n_jobs=N_JOBS, random_state=seed),
            use_smote=False,
            scale="none",
        )
        model.fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            model, X.iloc[valid], y.iloc[valid], scoring="average_precision",
            n_repeats=repeats, random_state=seed,
        )
        scores.append(result.importances_mean)
    table = pd.DataFrame(scores, columns=X.columns)
    return pd.DataFrame({"importance": table.mean(), "folds_positive": (table > 0).sum()})


def select_features(
    X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_SEED, folds: int = 5, repeats: int = 3
) -> dict[str, Any]:
    """Return the kept columns, the importance table and why each other column was dropped."""
    dropped = _drop_constant(X)
    dropped.update(_drop_correlated(X.drop(columns=list(dropped)), y, seed))
    survivors = [column for column in X.columns if column not in dropped]
    table = _importance(X[survivors], y, seed, folds, repeats).sort_values("importance", ascending=False)
    needed = int(np.ceil(0.8 * folds))
    selected = [c for c in table.index if table.loc[c, "importance"] > 0 and table.loc[c, "folds_positive"] >= needed]
    for column in table.index.difference(selected):
        dropped[column] = f"no reliable gain ({int(table.loc[column, 'folds_positive'])}/{folds} folds positive)"
    return {"selected": selected, "dropped": dropped, "table": table}


def run_feature_selection(dataset: pd.DataFrame, output_path: Path = FEATURE_SELECTION_PATH) -> dict[str, Any]:
    """Select on the training split, write the report and the machine-readable result."""
    train, _ = split_ids(dataset)
    numeric, categorical = get_feature_columns(dataset)
    result = select_features(train[numeric + categorical], train[TARGET])
    selected, dropped, table = result["selected"], result["dropped"], result["table"]

    lines = [
        "# Feature Selection",
        "",
        f"Run on the {len(train):,} training customers only; the test split plays no part.",
        "",
        f"**{len(numeric) + len(categorical)} candidate features -> {len(selected)} kept.**",
        "",
        "1. Drop columns where one value covers at least 99% of rows.",
        "2. For numeric pairs with |Spearman| > 0.90 keep one (Kaggle columns first, then higher mutual information).",
        "3. Keep a column only if shuffling it lowers held-out PR-AUC in at least 4 of 5 folds.",
        "",
        "## Kept",
        "",
        "| Feature | Source | Mean PR-AUC loss when shuffled | Folds positive |",
        "|---|---|---:|---:|",
    ]
    for name in selected:
        source = "Kaggle" if name in BASE_FEATURES else "Derived / simulated"
        lines.append(f"| `{name}` | {source} | {table.loc[name, 'importance']:.4f} | {int(table.loc[name, 'folds_positive'])}/5 |")
    lines += ["", "## Dropped", "", "| Feature | Reason |", "|---|---|"]
    lines += [f"| `{name}` | {reason} |" for name, reason in sorted(dropped.items())]
    lines += [
        "",
        "This list is for the final fit. When feature sets are compared in Module 5, the selection is repeated inside "
        "every cross-validation fold, so the comparison is not biased towards the selected set.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "candidates": len(numeric) + len(categorical),
        "selected": selected,
        "dropped": dropped,
        "importance": table["importance"].round(5).to_dict(),
    }
    save_json(METRICS_DIR / "feature_selection.json", payload)
    LOGGER.info("Feature selection: %s -> %s features", payload["candidates"], len(selected))
    return payload
