"""Module 5, branch A — churn classification.

Every choice (feature set, algorithm, imbalance handling, hyper-parameters) is
made with cross-validation on the training split. The test split is scored once,
at the end, by the chosen model and a logistic baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedKFold

# scikit-learn must be imported before xgboost: on macOS it provides the OpenMP runtime.
from xgboost import XGBClassifier

from .config import (
    BREAK_EVEN_PROBABILITY,
    CHURN_MODEL_PATH,
    CONTACT_CAPACITY,
    CV_FOLDS,
    ID_COL,
    METRICS_DIR,
    MODEL_REPORT_PATH,
    N_JOBS,
    RANDOM_SEED,
    RETENTION_CAMPAIGN_COST_USD,
    TARGET,
    VALUE_PER_CONTACTED_CHURNER_USD,
)
from .feature_selection import BASE_FEATURES, select_features
from .pipeline import build_training_pipeline, get_feature_columns, split_ids
from .plotting import ACCENT, INK, MUTED, PRIMARY, new_figure, save_figure
from .utils import get_logger, save_json

LOGGER = get_logger(__name__)

MODEL_NAMES = {
    "dummy": "No model (base rate)",
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
SET_NAMES = {"base": "Kaggle profile", "selected": "Selected", "all": "All features"}
IMBALANCE_NAMES = {"none": "None", "class_weight": "Class weights", "smote": "SMOTE"}
SEARCH_SPACE = {
    "random_forest": {
        "n_estimators": [300, 500],
        "max_depth": [6, 8, 10, 14, None],
        "min_samples_leaf": [2, 5, 10, 20],
        "max_features": ["sqrt", 0.5, 0.8],
    },
    "xgboost": {
        "n_estimators": [150, 250, 400],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "max_depth": [2, 3, 4, 5],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1, 5, 10],
    },
    "logistic": {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def make_estimator(name: str, imbalance: str = "none", params: dict[str, Any] | None = None) -> Any:
    weighted = imbalance == "class_weight"
    params = params or {}
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic":
        return LogisticRegression(
            **{"max_iter": 3_000, "class_weight": "balanced" if weighted else None, **params}
        )
    if name == "random_forest":
        defaults = {"n_estimators": 300, "min_samples_leaf": 5, "class_weight": "balanced" if weighted else None}
        return RandomForestClassifier(**{**defaults, "n_jobs": N_JOBS, "random_state": RANDOM_SEED, **params})
    if name == "xgboost":
        defaults = {
            "n_estimators": 250, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.85,
            "colsample_bytree": 0.8, "scale_pos_weight": 4.0 if weighted else 1.0,
        }
        return XGBClassifier(**{**defaults, "n_jobs": N_JOBS, "random_state": RANDOM_SEED, **params})
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(name: str, imbalance: str = "none", params: dict[str, Any] | None = None) -> Any:
    return build_training_pipeline(
        make_estimator(name, imbalance, params),
        use_smote=imbalance == "smote",
        scale="standard" if name == "logistic" or imbalance == "smote" else "none",
    )


def expected_value(y: np.ndarray, contacted: np.ndarray) -> float:
    """Net campaign value in USD, using the observed labels."""
    y, contacted = np.asarray(y), np.asarray(contacted, dtype=bool)
    return float(y[contacted].sum() * VALUE_PER_CONTACTED_CHURNER_USD - contacted.sum() * RETENTION_CAMPAIGN_COST_USD)


def top_share_mask(probabilities: np.ndarray, share: float) -> np.ndarray:
    count = int(round(len(probabilities) * share))
    mask = np.zeros(len(probabilities), dtype=bool)
    mask[np.argsort(-np.asarray(probabilities), kind="stable")[:count]] = True
    return mask


def lift_at(y: np.ndarray, probabilities: np.ndarray, share: float) -> float:
    y = np.asarray(y)
    return float(y[top_share_mask(probabilities, share)].mean() / y.mean())


def classification_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y)
    flagged = np.asarray(probabilities) >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
        "f1": float(f1_score(y, flagged)),
        "lift_10": lift_at(y, probabilities, 0.10),
        "lift_20": lift_at(y, probabilities, 0.20),
        "flagged_share": float(flagged.mean()),
    }


def bootstrap_intervals(
    y: np.ndarray, probabilities: np.ndarray, threshold: float, rounds: int = 500, seed: int = RANDOM_SEED
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    rows = []
    for _ in range(rounds):
        index = rng.integers(0, len(y), len(y))
        rows.append(classification_metrics(y[index], probabilities[index], threshold))
    frame = pd.DataFrame(rows)
    return {column: frame[column].quantile([0.025, 0.975]).round(4).tolist() for column in frame}


def cross_validate(
    X: pd.DataFrame, y: pd.Series, name: str, imbalance: str,
    folds: list[tuple[np.ndarray, np.ndarray]], fold_columns: list[list[str]],
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return out-of-fold probabilities and per-fold scores."""
    out_of_fold = np.zeros(len(X))
    scores = []
    for (train, valid), columns in zip(folds, fold_columns):
        model = make_pipeline(name, imbalance, params)
        model.fit(X.iloc[train][columns], y.iloc[train])
        probabilities = model.predict_proba(X.iloc[valid][columns])[:, 1]
        out_of_fold[valid] = probabilities
        scores.append(classification_metrics(y.iloc[valid], probabilities, BREAK_EVEN_PROBABILITY))
    return out_of_fold, pd.DataFrame(scores)


def _summary(scores: pd.DataFrame) -> dict[str, float]:
    row = {column: float(scores[column].mean()) for column in scores}
    row["pr_auc_se"] = float(scores["pr_auc"].std(ddof=1) / np.sqrt(len(scores)))
    return row


def choose_champion(results: pd.DataFrame) -> pd.Series:
    """One-standard-error rule: near the best PR-AUC, prefer fewer features, then lower Brier."""
    best = results.loc[results["pr_auc"].idxmax()]
    close = results[results["pr_auc"] >= best["pr_auc"] - best["pr_auc_se"]].copy()
    close["size"] = close["feature_set"].map({"base": 0, "selected": 1, "all": 2})
    return close.sort_values(["size", "brier"]).iloc[0]


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------
def run_modeling(dataset: pd.DataFrame, selected: list[str]) -> dict[str, Any]:
    """Compare, tune, choose, test once and persist the churn model."""
    train, test = split_ids(dataset)
    numeric, categorical = get_feature_columns(dataset)
    X, y = train[numeric + categorical], train[TARGET].astype(int)
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_SEED).split(X, y))

    LOGGER.info("Repeating feature selection inside %s folds", CV_FOLDS)
    columns = {
        "base": [BASE_FEATURES] * CV_FOLDS,
        "all": [numeric + categorical] * CV_FOLDS,
        "selected": [
            select_features(X.iloc[index], y.iloc[index], folds=3, repeats=2)["selected"] for index, _ in folds
        ],
    }

    rows = [{"model": "dummy", "feature_set": "base", "imbalance": "none",
             **_summary(cross_validate(X, y, "dummy", "none", folds, columns["base"])[1])}]
    for model in ("logistic", "random_forest", "xgboost"):
        for feature_set in ("base", "selected", "all"):
            for imbalance in ("none", "class_weight", "smote"):
                _, scores = cross_validate(X, y, model, imbalance, folds, columns[feature_set])
                rows.append({"model": model, "feature_set": feature_set, "imbalance": imbalance, **_summary(scores)})
        LOGGER.info("Compared %s", MODEL_NAMES[model])
    rows[0]["lift_10"] = rows[0]["lift_20"] = 1.0  # constant scores have no order, so ties decide otherwise
    results = pd.DataFrame(rows)
    champion = choose_champion(results)
    name, feature_set, imbalance = champion["model"], champion["feature_set"], champion["imbalance"]

    # Small random search around the winner; the defaults stay in the contest.
    default_oof, default_scores = cross_validate(X, y, name, imbalance, folds, columns[feature_set])
    best = {"params": {}, "oof": default_oof, **_summary(default_scores)}
    for params in ParameterSampler(SEARCH_SPACE[name], n_iter=min(20, len(SEARCH_SPACE[name]) * 7), random_state=RANDOM_SEED):
        oof, scores = cross_validate(X, y, name, imbalance, folds, columns[feature_set], params)
        candidate = _summary(scores)
        if candidate["pr_auc"] > best["pr_auc"]:
            best = {"params": params, "oof": oof, **candidate}
    LOGGER.info("Champion: %s / %s / %s, CV PR-AUC %.3f (default %.3f)",
                name, feature_set, imbalance, best["pr_auc"], champion["pr_auc"])

    features = {"base": BASE_FEATURES, "all": numeric + categorical, "selected": selected}[feature_set]
    model = make_pipeline(name, imbalance, best["params"]).fit(X[features], y)
    baseline = make_pipeline("logistic").fit(X[BASE_FEATURES], y)

    ablation = _sensitive_ablation(X, y, name, imbalance, best["params"], folds, columns[feature_set])
    y_test = test[TARGET].astype(int).to_numpy()
    p_test = model.predict_proba(test[features])[:, 1]
    p_baseline = baseline.predict_proba(test[BASE_FEATURES])[:, 1]
    threshold = BREAK_EVEN_PROBABILITY

    matrix = confusion_matrix(y_test, p_test >= threshold)
    importance = permutation_importance(
        model, test[features], y_test, scoring="average_precision", n_repeats=10, random_state=RANDOM_SEED
    )
    result = {
        "champion": {
            "model": name, "model_name": MODEL_NAMES[name], "feature_set": feature_set, "imbalance": imbalance,
            "params": best["params"], "features": features,
        },
        "threshold": threshold,
        "train_rows": len(train), "test_rows": len(test),
        "cv": results.to_dict("records"),
        "cv_tuned": {k: v for k, v in best.items() if k not in {"params", "oof"}},
        "test": classification_metrics(y_test, p_test, threshold),
        "test_interval": bootstrap_intervals(y_test, p_test, threshold),
        "baseline_test": classification_metrics(y_test, p_baseline, threshold),
        "confusion": {"tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]), "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1])},
        "campaign": _campaign_table(y_test, p_test, p_baseline, threshold),
        "calibration": _calibration_table(y_test, p_test),
        "importance": dict(sorted(zip(features, importance.importances_mean.round(5).tolist()), key=lambda kv: -kv[1])),
        "sensitive_ablation": ablation,
        "subgroups": _subgroup_table(test, y_test, p_test, threshold),
        "oof_best_threshold": _best_threshold(y.to_numpy(), best["oof"]),
    }
    CHURN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CHURN_MODEL_PATH, compress=3)
    scores = pd.concat([
        pd.DataFrame({ID_COL: train[ID_COL], "churn_probability": best["oof"], "split": "train"}),
        pd.DataFrame({ID_COL: test[ID_COL], "churn_probability": p_test, "split": "test"}),
    ])
    save_json(METRICS_DIR / "classification.json", result)
    _plot(result, y_test, p_test, p_baseline)
    write_model_report(result)
    LOGGER.info("Test once: ROC-AUC %.3f, PR-AUC %.3f, lift@10%% %.2f",
                result["test"]["roc_auc"], result["test"]["pr_auc"], result["test"]["lift_10"])
    return {"result": result, "scores": scores, "folds": folds, "fold_columns": columns[feature_set]}


def _best_threshold(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    grid = np.round(np.arange(0.05, 0.61, 0.01), 2)
    values = [expected_value(y, probabilities >= t) / len(y) for t in grid]
    best = int(np.argmax(values))
    at_break_even = expected_value(y, probabilities >= BREAK_EVEN_PROBABILITY) / len(y)
    return {"threshold": float(grid[best]), "value_per_customer": values[best], "value_at_break_even": at_break_even}


def _campaign_table(y: np.ndarray, p: np.ndarray, p_baseline: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    policies = [
        ("Contact everyone", np.ones(len(y), dtype=bool)),
        ("Logistic baseline, top 10%", top_share_mask(p_baseline, CONTACT_CAPACITY)),
        ("Model, top 10%", top_share_mask(p, CONTACT_CAPACITY)),
        ("Model, top 20%", top_share_mask(p, 0.20)),
        (f"Model, all above {threshold:.2%}", p >= threshold),
    ]
    return [
        {"policy": name, "contacted": int(mask.sum()), "churners_reached": int(y[mask].sum()),
         "precision": float(y[mask].mean()), "recall": float(y[mask].sum() / y.sum()),
         "net_value": expected_value(y, mask)}
        for name, mask in policies
    ]


def _calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    frame = pd.DataFrame({"y": y, "p": p, "bin": pd.qcut(p, bins, labels=False, duplicates="drop")})
    grouped = frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), customers=("y", "size"))
    return grouped.reset_index(drop=True).to_dict("records")


def _sensitive_ablation(X, y, name, imbalance, params, folds, fold_columns) -> list[dict[str, Any]]:
    """What does it cost to leave out columns that raise a fairness question?"""
    rows = []
    for label, removed in [("Full model", []), ("Without gender", ["gender"]), ("Without country", ["geography"]),
                           ("Without gender and country", ["gender", "geography"]), ("Without age", ["age"])]:
        reduced = [[c for c in columns if c not in removed] for columns in fold_columns]
        row = _summary(cross_validate(X, y, name, imbalance, folds, reduced, params)[1])
        rows.append({"variant": label, "pr_auc": row["pr_auc"], "roc_auc": row["roc_auc"], "lift_10": row["lift_10"]})
    return rows


def _subgroup_table(test: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    age = pd.cut(test["age"], [0, 40, 60, 200], right=False, labels=["Under 40", "40-59", "60+"]).astype(str)
    rows = []
    for dimension, values in [("Gender", test["gender"]), ("Country", test["geography"]), ("Age", age)]:
        for group in sorted(values.unique()):
            mask = (values == group).to_numpy()
            flagged = p[mask] >= threshold
            rows.append({
                "dimension": dimension, "group": str(group), "customers": int(mask.sum()),
                "churn_rate": float(y[mask].mean()), "mean_score": float(p[mask].mean()),
                "flagged_share": float(flagged.mean()), "recall": float(recall_score(y[mask], flagged)),
                "false_positive_rate": float(flagged[y[mask] == 0].mean()),
                "roc_auc": float(roc_auc_score(y[mask], p[mask])),
            })
    return rows


def _plot(result: dict[str, Any], y: np.ndarray, p: np.ndarray, p_baseline: np.ndarray) -> None:
    shares = np.arange(1, 101) / 100
    fig, ax = new_figure()
    for label, scores, color in [(result["champion"]["model_name"], p, PRIMARY), ("Logistic baseline", p_baseline, ACCENT)]:
        gains = [y[top_share_mask(scores, s)].sum() / y.sum() * 100 for s in shares]
        ax.plot(shares * 100, gains, color=color, linewidth=2, label=label)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle="--", label="Random order")
    ax.axvline(CONTACT_CAPACITY * 100, color=INK, linewidth=1)
    ax.annotate("10% contact\ncapacity", (CONTACT_CAPACITY * 100 + 1, 4), color=INK, fontsize=9)
    ax.set(xlabel="Customers contacted, highest score first (%)", ylabel="Churners reached (%)", xlim=(0, 100), ylim=(0, 101))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save_figure(fig, "model_gains.png")

    fig, ax = new_figure()
    grid = np.arange(0.02, 0.81, 0.01)
    ax.plot(grid * 100, [expected_value(y, p >= t) / 1000 for t in grid], color=PRIMARY, linewidth=2)
    ax.axvline(BREAK_EVEN_PROBABILITY * 100, color=INK, linewidth=1)
    ax.annotate(f"Break-even {BREAK_EVEN_PROBABILITY:.2%}", (BREAK_EVEN_PROBABILITY * 100 + 1, 1), color=INK, fontsize=9)
    ax.set(xlabel="Contact customers with a score above (%)", ylabel="Net value on the test split (USD thousand)")
    save_figure(fig, "model_expected_value.png")

    fig, ax = new_figure(5.0, 4.0)
    table = pd.DataFrame(result["calibration"]) * 100
    ax.plot([0, 100], [0, 100], color=MUTED, linestyle="--", linewidth=1)
    ax.plot(table["predicted"], table["observed"], color=PRIMARY, linewidth=2, marker="o", markersize=6)
    ax.set(xlabel="Mean predicted churn (%)", ylabel="Observed churn (%)")
    save_figure(fig, "model_calibration.png")

    fig, ax = new_figure()
    top = pd.Series(result["importance"]).head(10).sort_values()
    ax.barh(top.index, top.values, color=PRIMARY, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("PR-AUC lost when the feature is shuffled (test split)")
    save_figure(fig, "model_importance.png")


def write_model_report(result: dict[str, Any], path: Path = MODEL_REPORT_PATH) -> Path:
    champion, test, interval, base = (result[k] for k in ("champion", "test", "test_interval", "baseline_test"))
    lines = [
        "# Churn Model Report",
        "",
        f"**Chosen model:** {champion['model_name']} · features: {SET_NAMES[champion['feature_set']]} "
        f"({len(champion['features'])}) · imbalance handling: {IMBALANCE_NAMES[champion['imbalance']]}",
        "",
        "Rule fixed in code (`choose_champion`): take every setup within one standard error of the best "
        "cross-validated PR-AUC, prefer fewer features, then the lower Brier score. PR-AUC leads because only "
        "one customer in five churns.",
        "",
        f"## Test split (scored once, {result['test_rows']:,} customers)",
        "",
        "| Metric | Chosen model | 95% bootstrap interval | Logistic baseline |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("lift_10", "Lift, top 10%"), ("lift_20", "Lift, top 20%"),
                       ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("brier", "Brier score (lower is better)")]:
        low, high = interval[key]
        lines.append(f"| {label} | {test[key]:.3f} | {low:.3f} to {high:.3f} | {base[key]:.3f} |")
    c, best = result["confusion"], result["oof_best_threshold"]
    lines += [
        "",
        f"Precision, recall and F1 use the break-even threshold of **{result['threshold']:.2%}** "
        f"(cost 45 / value 240 per contacted churner), not 0.5. In cross-validation the best threshold was "
        f"{best['threshold']:.2f} (USD {best['value_per_customer']:.2f} per customer, against "
        f"{best['value_at_break_even']:.2f} at break-even), so the rule from the business case is close to optimal.",
        "",
        f"Confusion matrix: {c['tp']} churners flagged, {c['fn']} missed, {c['fp']} false alarms, {c['tn']} correctly left alone.",
        "",
        "## Campaign value on the test split",
        "",
        "Assumes USD 1,200 lifetime value, 20% campaign success and USD 45 per contact. None of these come from the data.",
        "",
        "| Policy | Contacted | Churners reached | Precision | Recall | Net value (USD) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {r['policy']} | {r['contacted']:,} | {r['churners_reached']:,} | {r['precision']:.1%} | {r['recall']:.1%} | {r['net_value']:,.0f} |"
              for r in result["campaign"]]
    lines += ["", f"## Cross-validation comparison ({CV_FOLDS} folds, training split)", "",
              "| Model | Features | Imbalance | PR-AUC (± SE) | ROC-AUC | Lift 10% | Precision | Recall | F1 | Brier |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(result["cv"], key=lambda r: -r["pr_auc"]):
        lines.append(f"| {MODEL_NAMES[r['model']]} | {SET_NAMES[r['feature_set']]} | {IMBALANCE_NAMES[r['imbalance']]} | "
                     f"{r['pr_auc']:.3f} ± {r['pr_auc_se']:.3f} | {r['roc_auc']:.3f} | {r['lift_10']:.2f} | "
                     f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['brier']:.3f} |")
    tuned = f"with `{champion['params']}`" if champion["params"] else "(no draw beat the default parameters)"
    lines += ["", f"After a 20-draw random search the chosen setup has PR-AUC {result['cv_tuned']['pr_auc']:.3f} {tuned}. "
              "Class weights and SMOTE inflate the scores, so precision and recall at a fixed threshold are not "
              "comparable across those rows; PR-AUC and Brier are.", "",
              "## What drives the score", "", "| Feature | PR-AUC lost when shuffled (test) |", "|---|---:|"]
    lines += [f"| `{k}` | {v:.4f} |" for k, v in list(result["importance"].items())[:12]]
    lines += ["", "These are associations, not causes.", "", "## Fairness checks", "",
              "Cross-validated cost of leaving out sensitive columns:", "", "| Variant | PR-AUC | ROC-AUC | Lift 10% |", "|---|---:|---:|---:|"]
    lines += [f"| {r['variant']} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['lift_10']:.2f} |" for r in result["sensitive_ablation"]]
    lines += ["", "Test split by group at the break-even threshold:", "",
              "| Group | Customers | Churn | Mean score | Flagged | Recall | False positive rate | ROC-AUC |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['dimension']}: {r['group']} | {r['customers']:,} | {r['churn_rate']:.1%} | {r['mean_score']:.1%} | {r['flagged_share']:.1%} | "
              f"{r['recall']:.1%} | {r['false_positive_rate']:.1%} | {r['roc_auc']:.3f} |" for r in result["subgroups"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
