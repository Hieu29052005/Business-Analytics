"""Module 7 — data drift, performance over time and retraining triggers.

Incoming batches are compared with a frozen reference: the training customers.
The project has no live traffic, so six monthly batches are **simulated** from
held-out test customers, some with a known change planted in them. Those known
changes also let us check that the alarms ring when they should.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from .config import (
    AUC_DROP_ALERT,
    BREAK_EVEN_PROBABILITY,
    DRIFT_SHARE_ALERT,
    METRICS_DIR,
    MIN_BATCH_SIZE,
    MONITORING_REPORT_PATH,
    PSI_ALERT,
    PSI_WARNING,
    RANDOM_SEED,
    RECALL_DROP_ALERT,
    TARGET,
)
from .plotting import INK, MUTED, PRIMARY, STATUS, STATUS_LABELS, new_figure, save_figure
from .segmentation import SEGMENT_FEATURES
from .utils import get_logger, save_json

LOGGER = get_logger(__name__)

SCORE = "churn_probability"
MONITORED = [
    "credit_score", "geography", "gender", "age", "tenure", "balance", "num_of_products",
    "has_cr_card", "is_active_member", "estimated_salary", *SEGMENT_FEATURES,
]
DECISIONS = {
    "ok": "No action",
    "warning": "Watch: check the flagged features next month",
    "investigate": "Investigate: find the cause, confirm data quality, collect labels early",
    "retrain": "Retrain: refit on recent labelled data, compare with the current model, then replace it",
    "insufficient": f"Fewer than {MIN_BATCH_SIZE} customers: combine with the next batch",
}
BATCH_SIZE = 1_000
# Share of two-product stayers who leave when a rival makes an offer.
CONCEPT_SHARES = {"concept_small": 0.04, "concept_medium": 0.08, "concept": 0.25}
SCENARIOS: list[tuple[str, str, str]] = [
    ("Month 1", "stable", "No change"),
    ("Month 2", "stable", "No change"),
    ("Month 3", "mix", "Campaign brings older customers and more from Germany"),
    ("Month 4", "mix_strong", "Same campaign, much larger"),
    ("Month 5", "concept", "Rival offer: 25% of two-product customers who would have stayed leave"),
    ("Month 6", "stable", "Back to normal"),
]


# ---------------------------------------------------------------------------
# Drift statistics
# ---------------------------------------------------------------------------
def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI with bins taken from the reference. Empty bins are floored at half a customer."""
    reference, current = reference.dropna(), current.dropna()
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > bins:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        expected = np.histogram(reference, edges)[0]
        actual = np.histogram(current, edges)[0]
    else:
        levels = sorted(set(reference.unique()) | set(current.unique()), key=str)
        expected = reference.value_counts().reindex(levels, fill_value=0).to_numpy()
        actual = current.value_counts().reindex(levels, fill_value=0).to_numpy()
    p = np.maximum(expected, 0.5) / max(expected.sum(), 1)
    q = np.maximum(actual, 0.5) / max(actual.sum(), 1)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_table(reference: pd.DataFrame, batch: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """PSI for every column plus the KS distance for numeric ones, worst first."""
    rows = []
    for column in columns:
        psi = population_stability_index(reference[column], batch[column])
        ks = None
        if pd.api.types.is_numeric_dtype(reference[column]):
            ks = float(ks_2samp(reference[column].dropna(), batch[column].dropna()).statistic)
        rows.append({"feature": column, "psi": psi, "ks": ks,
                     "status": "alert" if psi >= PSI_ALERT else "warning" if psi >= PSI_WARNING else "ok"})
    return sorted(rows, key=lambda r: -r["psi"])


def performance(frame: pd.DataFrame) -> dict[str, float]:
    y, p = frame[TARGET].to_numpy(), frame[SCORE].to_numpy()
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "recall": float(recall_score(y, p >= BREAK_EVEN_PROBABILITY)),
        "churn_rate": float(y.mean()), "mean_score": float(p.mean()),
    }


def evaluate_batch(reference: pd.DataFrame, batch: pd.DataFrame, baseline: dict[str, float]) -> dict[str, Any]:
    """Apply the triggers to one batch. Performance is checked only when labels are present."""
    if len(batch) < MIN_BATCH_SIZE:
        return {"customers": len(batch), "decision": "insufficient", "reasons": [], "drift": []}
    columns = [c for c in MONITORED if c in batch.columns and c in reference.columns]
    drift = drift_table(reference, batch, columns + [SCORE])
    score_psi = next(row["psi"] for row in drift if row["feature"] == SCORE)
    features = [row for row in drift if row["feature"] != SCORE]
    alert_share = float(np.mean([row["status"] == "alert" for row in features]))
    reasons, decision = [], "ok"
    if any(row["status"] != "ok" for row in drift):
        decision = "warning"
        reasons.append("PSI above 0.10: " + ", ".join(r["feature"] for r in drift if r["status"] != "ok"))
    if score_psi >= PSI_ALERT or alert_share >= DRIFT_SHARE_ALERT:
        decision = "investigate"
        reasons.append(f"score PSI {score_psi:.2f}, {alert_share:.0%} of features above {PSI_ALERT}")
    metrics = None
    if TARGET in batch.columns and batch[TARGET].nunique() == 2:
        metrics = performance(batch)
        auc_drop, recall_drop = baseline["roc_auc"] - metrics["roc_auc"], baseline["recall"] - metrics["recall"]
        if auc_drop > AUC_DROP_ALERT or recall_drop > RECALL_DROP_ALERT:
            decision = "retrain"
            reasons.append(f"ROC-AUC change {-auc_drop:+.3f}, recall change {-recall_drop:+.3f}")
    return {"customers": len(batch), "decision": decision, "reasons": reasons, "score_psi": score_psi,
            "alert_share": alert_share, "performance": metrics, "drift": drift}


# ---------------------------------------------------------------------------
# Simulated batches
# ---------------------------------------------------------------------------
def simulate_batch(pool: pd.DataFrame, scenario: str, rng: np.random.Generator, size: int = BATCH_SIZE) -> pd.DataFrame:
    """Draw a batch from held-out customers, with a known change for some scenarios."""
    weights = np.ones(len(pool))
    if scenario.startswith("mix"):
        strength = 3.0 if scenario == "mix_strong" else 1.0
        weights = weights * np.where(pool["geography"] == "Germany", 1 + strength, 1)
        weights = weights * np.where(pool["age"] >= 45, 1 + strength, 1)
    index = rng.choice(len(pool), size=size, replace=True, p=weights / weights.sum())
    batch = pool.iloc[index].reset_index(drop=True)
    if scenario.startswith("concept"):
        share = CONCEPT_SHARES[scenario]
        leaving = (batch["num_of_products"] == 2) & (batch[TARGET] == 0) & (rng.random(size) < share)
        batch.loc[leaving, TARGET] = 1
    return batch


def alarm_rates(reference: pd.DataFrame, pool: pd.DataFrame, baseline: dict[str, float], repeats: int = 100) -> list[dict[str, Any]]:
    """How often does each decision come up when a scenario is repeated many times?"""
    rows = []
    for scenario, label in [("stable", "No change"), ("mix", "Mild change in customer mix"),
                            ("mix_strong", "Strong change in customer mix"), ("concept_small", "Rival offer, 4% accept"),
                            ("concept_medium", "Rival offer, 8% accept"), ("concept", "Rival offer, 25% accept")]:
        rng = np.random.default_rng(RANDOM_SEED + 1)
        decisions = pd.Series([evaluate_batch(reference, simulate_batch(pool, scenario, rng), baseline)["decision"] for _ in range(repeats)])
        rows.append({"scenario": label, **{d: float((decisions == d).mean()) for d in ("ok", "warning", "investigate", "retrain")}})
    return rows


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------
def run_monitoring(scored: pd.DataFrame, repeats: int = 100) -> dict[str, Any]:
    """Evaluate the simulated months and write the report, the figures and the history."""
    reference, pool = scored[scored["split"] == "train"], scored[scored["split"] == "test"]
    baseline = performance(reference)  # out-of-fold scores, so not optimistic
    rng = np.random.default_rng(RANDOM_SEED)
    history = [
        {"month": month, "scenario": text, **evaluate_batch(reference, simulate_batch(pool, scenario, rng), baseline)}
        for month, scenario, text in SCENARIOS
    ]
    result = {
        "simulated": True, "baseline": baseline, "history": history,
        "alarm_rates": alarm_rates(reference, pool, baseline, repeats), "decisions": DECISIONS,
        "thresholds": {"psi_warning": PSI_WARNING, "psi_alert": PSI_ALERT, "drift_share": DRIFT_SHARE_ALERT,
                       "auc_drop": AUC_DROP_ALERT, "recall_drop": RECALL_DROP_ALERT, "min_batch": MIN_BATCH_SIZE},
    }
    save_json(METRICS_DIR / "monitoring.json", result)
    _plot(result)
    write_monitoring_report(result)
    LOGGER.info("Monitoring: %s", {row["month"]: row["decision"] for row in history})
    return result


def check_external_batch(scored: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Score a CSV of new customers (Kaggle column names accepted) and apply the triggers."""
    from .data_generation import normalise_columns
    from .serving import PROFILE_FIELDS, ChurnService

    batch = normalise_columns(pd.read_csv(path))
    missing = [name for name in PROFILE_FIELDS if name not in batch.columns]
    if missing:
        raise ValueError(f"Batch {path} is missing columns: {missing}")
    batch[SCORE] = ChurnService().score(batch)
    reference = scored[scored["split"] == "train"]
    result = evaluate_batch(reference, batch, performance(reference))
    LOGGER.info("Batch %s: %s customers -> %s. %s", path.name, f"{len(batch):,}", result["decision"], "; ".join(result["reasons"]))
    return result


def _plot(result: dict[str, Any]) -> None:
    history, baseline = result["history"], result["baseline"]
    months = [row["month"].replace("Month ", "M") for row in history]

    names = [c for c in MONITORED] + [SCORE]
    psi = pd.DataFrame({m: {r["feature"]: r["psi"] for r in row["drift"]} for m, row in zip(months, history)}).loc[names]
    psi = psi.loc[psi.max(axis=1).sort_values(ascending=False).index[:10]]
    fig, ax = new_figure(7.6, 4.2)
    ax.imshow(np.minimum(psi, 0.4), cmap="Oranges", vmin=0, vmax=0.4, aspect="auto")
    ax.set_xticks(range(len(months)), months)
    ax.set_yticks(range(len(psi)), psi.index)
    ax.grid(visible=False)
    for i in range(psi.shape[0]):
        for j in range(psi.shape[1]):
            value = psi.iat[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9, color="white" if value > 0.28 else INK,
                    fontweight="bold" if value >= PSI_ALERT else "normal")
    ax.set_title("PSI against the training customers (simulated months)", loc="left", fontsize=10)
    save_figure(fig, "monitoring_psi.png")

    fig, axes = new_figure(8.0, 3.2, ncols=2)
    for ax, key, label, drop in zip(axes, ["roc_auc", "recall"], ["ROC-AUC", "Recall at break-even"], [AUC_DROP_ALERT, RECALL_DROP_ALERT]):
        ax.plot(months, [row["performance"][key] for row in history], color=PRIMARY, linewidth=2, marker="o")
        ax.axhline(baseline[key], color=MUTED, linewidth=1, linestyle="--")
        ax.axhline(baseline[key] - drop, color=STATUS["alert"], linewidth=1)
        ax.annotate("Baseline", (0, baseline[key]), xytext=(0, 4), textcoords="offset points", fontsize=8, color=MUTED)
        ax.annotate("Retrain below this line", (0, baseline[key] - drop), xytext=(0, -11), textcoords="offset points", fontsize=8, color=STATUS["alert"])
        ax.set(title=label, ylim=(0.4, 1.0))
    save_figure(fig, "monitoring_performance.png")


def write_monitoring_report(result: dict[str, Any], path: Path = MONITORING_REPORT_PATH) -> Path:
    base = result["baseline"]
    lines = [
        "# Monitoring Report", "",
        "> **Simulated months.** There is no live traffic. Batches of 1,000 are drawn from the 2,000 held-out test customers, "
        "and the change in months 3-5 is planted on purpose. This report demonstrates the monitoring, not a real event.", "",
        "## Triggers", "",
        "| Decision | Condition | What the team does |", "|---|---|---|",
        f"| Watch | any PSI of {PSI_WARNING:.2f} or more | {DECISIONS['warning'].split(': ')[1].capitalize()} |",
        f"| Investigate | score PSI of {PSI_ALERT:.2f} or more, or {DRIFT_SHARE_ALERT:.0%} of features at {PSI_ALERT:.2f} or more | {DECISIONS['investigate'].split(': ')[1].capitalize()} |",
        f"| Retrain | ROC-AUC falls by more than {AUC_DROP_ALERT:.2f} or recall by more than {RECALL_DROP_ALERT:.2f} | {DECISIONS['retrain'].split(': ')[1].capitalize()} |",
        f"| None | batch below {MIN_BATCH_SIZE} customers | {DECISIONS['insufficient'].split(': ')[1].capitalize()} |", "",
        "PSI compares two distributions: below 0.10 is normal variation, 0.20 or more is a clear shift. Drift can be checked on "
        "the day data arrives. Performance needs churn labels, which arrive about one quarter later.", "",
        f"Baseline from out-of-fold training scores: ROC-AUC {base['roc_auc']:.3f}, PR-AUC {base['pr_auc']:.3f}, recall {base['recall']:.3f}.", "",
        "## Six simulated months", "",
        "| Month | What was planted | Score PSI | Features at 0.20+ | ROC-AUC | Recall | Churn | Decision |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in result["history"]:
        p = r["performance"]
        lines.append(f"| {r['month']} | {r['scenario']} | {r['score_psi']:.3f} | {r['alert_share']:.0%} | {p['roc_auc']:.3f} | "
                     f"{p['recall']:.3f} | {p['churn_rate']:.1%} | **{r['decision']}** |")
    lines += ["", "Reasons:", ""]
    lines += [f"- **{r['month']}**: {'; '.join(r['reasons'])}" for r in result["history"] if r["reasons"]]
    lines += ["", "## Do the alarms work?", "", "Each scenario repeated many times; share of batches with each decision.", "",
              "| Scenario | No action | Watch | Investigate | Retrain |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['scenario']} | {r['ok']:.0%} | {r['warning']:.0%} | {r['investigate']:.0%} | {r['retrain']:.0%} |" for r in result["alarm_rates"]]
    lines += ["", "The rival offer changes who leaves without changing the inputs, so PSI stays low and only labelled performance "
              "reveals it. That is why both kinds of check are needed. A small change of this kind can go unnoticed in a single "
              "month, so the trend matters as well as each alarm.", "",
              "## Checking a real batch", "", "```bash", "python -m src.run_pipeline monitor --batch new_customers.csv", "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
