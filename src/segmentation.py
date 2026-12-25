"""Module 5, branch B — behavioural customer segments and their link to churn.

The clustering never sees the churn label. The number of clusters follows a rule
fixed in code: among k = 3-6, keep solutions that are stable and have no tiny
cluster, then take the k with the best silhouette.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import (
    BREAK_EVEN_PROBABILITY,
    ID_COL,
    METRICS_DIR,
    RANDOM_SEED,
    RETENTION_CAMPAIGN_COST_USD,
    SEGMENTER_PATH,
    SEGMENT_REPORT_PATH,
    TARGET,
    VALUE_PER_CONTACTED_CHURNER_USD,
)
from .pipeline import split_ids
from .plotting import CATEGORICAL, INK, new_figure, save_figure
from .utils import get_logger, save_json

LOGGER = get_logger(__name__)

SEGMENT_FEATURES = {
    "frequency_total": "Transactions (12 months)",
    "monetary_total": "Transaction value (USD, 12 months)",
    "app_logins_total": "App logins (12 months)",
    "complaint_count_6m": "Complaints (6 months)",
    "digital_share": "Digital share of transactions",
}
LOG_FEATURES = [name for name in SEGMENT_FEATURES if name != "digital_share"]

K_RANGE = range(2, 9)
K_ACTIONABLE = range(3, 7)
MIN_STABILITY = 0.80
MIN_SEGMENT_SHARE = 0.10

QUIET, UNHAPPY, ENGAGED, ASSISTED, LIGHT = (
    "Quiet Accounts", "Recent Complainers", "Engaged Regulars", "Branch & ATM Users", "Light Digital Users",
)
COMPLAINT_Z = 0.8  # a cluster is named after complaints only if it is this far above average
SEGMENT_COLORS = dict(zip([ENGAGED, QUIET, UNHAPPY, ASSISTED, LIGHT], CATEGORICAL))
PLAYBOOK: dict[str, dict[str, str]] = {
    QUIET: {
        "description": "Few transactions and log-ins, lowest value, mostly inactive members",
        "action": "Call to learn why the account is quiet; offer help to make it the main account or a suitable second product",
        "channel": "Relationship manager",
        "measure": "90-day reactivation and retention",
    },
    UNHAPPY: {
        "description": "Normal activity, but at least one complaint in the last six months",
        "action": "Service recovery call within 5 working days; close the complaint before making any offer",
        "channel": "Customer care",
        "measure": "Complaint closure time and 90-day retention",
    },
    ENGAGED: {
        "description": "Highest activity and value, no recent complaint",
        "action": "Short in-app check-in for those above the break-even score; no blanket discount",
        "channel": "App",
        "measure": "Retention without incentive cost",
    },
    ASSISTED: {
        "description": "Active, but use branches and ATMs more than the app",
        "action": "Branch or phone check-in with guided app set-up; keep the human channel open",
        "channel": "Branch team",
        "measure": "90-day retention and share using the app",
    },
    LIGHT: {
        "description": "Prefer digital channels but transact less than the most engaged customers",
        "action": "In-app offer to make this the main account, such as a salary deposit",
        "channel": "App and email",
        "measure": "Share with a salary deposit",
    },
}
DEFAULT_PLAY = {
    "description": "Mixed behaviour", "action": "Standard retention offer when the score is above break-even",
    "channel": "Email", "measure": "90-day retention",
}


class BehaviourSegmenter(ClusterMixin, BaseEstimator):
    """Winsorise, log-transform, scale and cluster behavioural features."""

    def __init__(self, n_clusters: int = 4, seed: int = RANDOM_SEED):
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BehaviourSegmenter":
        frame = X[list(SEGMENT_FEATURES)].astype(float)
        self.median_ = frame.median()
        self.low_, self.high_ = frame.quantile(0.01), frame.quantile(0.99)
        self.scaler_ = StandardScaler().fit(self._prepare(X))
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.seed).fit(self.transform(X))
        self.labels_ = self.kmeans_.labels_
        self.names_ = name_clusters(pd.DataFrame(self.kmeans_.cluster_centers_, columns=list(SEGMENT_FEATURES)))
        return self

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X[list(SEGMENT_FEATURES)].astype(float).fillna(self.median_).clip(self.low_, self.high_, axis=1)
        frame[LOG_FEATURES] = np.log1p(frame[LOG_FEATURES])
        return frame

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._prepare(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.kmeans_.predict(self.transform(X))

    def predict_names(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([self.names_[label] for label in self.predict(X)], dtype=object)


def name_clusters(centers: pd.DataFrame) -> dict[int, str]:
    """Name each cluster from its standardised centre, not from its arbitrary number.

    Complaints come first because they call for a specific reaction; the other
    clusters are ordered by activity and then by use of digital channels.
    """
    left = centers
    names: dict[int, str] = {}

    def assign(label: int, persona: str) -> None:
        nonlocal left
        names[label] = persona
        left = left.drop(index=label)

    if left["complaint_count_6m"].max() >= COMPLAINT_Z:
        assign(left["complaint_count_6m"].idxmax(), UNHAPPY)
    activity = ["frequency_total", "monetary_total", "app_logins_total"]
    if len(left):
        assign(left[activity].mean(axis=1).idxmin(), QUIET)
    if len(left):
        assign(left[activity].mean(axis=1).idxmax(), ENGAGED)
    if len(left):
        lowest = left["digital_share"].idxmin()
        assign(lowest, ASSISTED if left.loc[lowest, "digital_share"] < 0 else LIGHT)
    for number, label in enumerate(left[activity].mean(axis=1).sort_values().index, start=1):
        names[label] = LIGHT if LIGHT not in names.values() else f"{LIGHT} {number}"
    return names


def playbook_for(segment: str) -> dict[str, str]:
    return PLAYBOOK.get(segment, DEFAULT_PLAY)


def evaluate_k(X: pd.DataFrame, repeats: int = 10, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Quality, size and stability (agreement after refitting on 80% samples) for each k."""
    rows = []
    for k in K_RANGE:
        model = BehaviourSegmenter(k, seed).fit(X)
        Z = model.transform(X)
        rng = np.random.default_rng(seed)
        agreement = []
        for repeat in range(repeats):
            index = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            other = KMeans(k, n_init=5, random_state=repeat).fit(Z[index])
            agreement.append(adjusted_rand_score(model.labels_, other.predict(Z)))
        rows.append({
            "k": k,
            "silhouette": float(silhouette_score(Z, model.labels_, sample_size=min(4_000, len(Z)), random_state=seed)),
            "davies_bouldin": float(davies_bouldin_score(Z, model.labels_)),
            "inertia": float(model.kmeans_.inertia_),
            "stability": float(np.mean(agreement)),
            "min_share": float(np.bincount(model.labels_).min() / len(Z)),
        })
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame) -> int:
    usable = table[table["k"].isin(K_ACTIONABLE)]
    valid = usable[(usable["stability"] >= MIN_STABILITY) & (usable["min_share"] >= MIN_SEGMENT_SHARE)]
    if valid.empty:
        return int(usable.loc[usable["stability"].idxmax(), "k"])
    return int(valid.loc[valid["silhouette"].idxmax(), "k"])


def _segment_table(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for segment, group in frame.groupby("segment"):
        rows.append({
            "segment": segment, "customers": len(group), "share": len(group) / len(frame),
            "churn_rate": float(group[TARGET].mean()), "share_of_churners": float(group[TARGET].sum() / frame[TARGET].sum()),
            "mean_score": float(group["churn_probability"].mean()),
            "age": float(group["age"].median()), "balance": float(group["balance"].mean()),
            "active_share": float(group["is_active_member"].mean()),
            **{name: float(group[name].median()) for name in SEGMENT_FEATURES},
            "digital_share": float(group["digital_share"].mean()),
            "complaint_count_6m": float(group["complaint_count_6m"].mean()),
        })
    return sorted(rows, key=lambda r: -r["churn_rate"])


def _campaign_by_segment(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Result on test customers of contacting everyone above the break-even score."""
    rows = []
    for segment, group in frame.groupby("segment"):
        chosen = group[group["churn_probability"] >= BREAK_EVEN_PROBABILITY]
        churners = int(chosen[TARGET].sum())
        rows.append({
            "segment": segment, "customers": len(group), "contacted": len(chosen), "churners_reached": churners,
            "precision": churners / max(len(chosen), 1),
            "net_value": churners * VALUE_PER_CONTACTED_CHURNER_USD - len(chosen) * RETENTION_CAMPAIGN_COST_USD,
            "net_value_all": float(group[TARGET].sum() * VALUE_PER_CONTACTED_CHURNER_USD - len(group) * RETENTION_CAMPAIGN_COST_USD),
        })
    return sorted(rows, key=lambda r: -r["net_value"])


def _segment_as_feature(train: pd.DataFrame, segments: np.ndarray, modeling: dict[str, Any]) -> dict[str, float]:
    from .modeling import cross_validate

    champion = modeling["result"]["champion"]
    X = train.assign(segment=segments)
    columns = [list(c) for c in modeling["fold_columns"]]
    _, without = cross_validate(X, train[TARGET], champion["model"], champion["imbalance"], modeling["folds"], columns, champion["params"])
    _, with_segment = cross_validate(
        X, train[TARGET], champion["model"], champion["imbalance"], modeling["folds"],
        [c + ["segment"] for c in columns], champion["params"],
    )
    gain = with_segment["pr_auc"] - without["pr_auc"]
    return {
        "pr_auc_without": float(without["pr_auc"].mean()), "pr_auc_with": float(with_segment["pr_auc"].mean()),
        "gain": float(gain.mean()), "gain_se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
    }


def run_segmentation(dataset: pd.DataFrame, modeling: dict[str, Any]) -> dict[str, Any]:
    """Fit on training customers, label everyone, join with churn scores and write the report."""
    train, _ = split_ids(dataset)
    table = evaluate_k(train)
    k = choose_k(table)
    model = BehaviourSegmenter(k).fit(train)
    Z = model.transform(train)
    ward = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)

    frame = dataset.merge(modeling["scores"], on=ID_COL, validate="one_to_one")
    frame["segment"] = model.predict_names(frame)
    result = {
        "k": k,
        "k_table": table.to_dict("records"),
        "features": SEGMENT_FEATURES,
        "ward": {
            "agreement": float(adjusted_rand_score(model.labels_, ward)),
            "silhouette_ward": float(silhouette_score(Z, ward, sample_size=min(4_000, len(Z)), random_state=RANDOM_SEED)),
            "silhouette_kmeans": float(silhouette_score(Z, model.labels_, sample_size=min(4_000, len(Z)), random_state=RANDOM_SEED)),
        },
        "segments": [{**row, **playbook_for(row["segment"])} for row in _segment_table(frame)],
        "campaign": _campaign_by_segment(frame[frame["split"] == "test"]),
        "segment_as_feature": _segment_as_feature(train, model.predict_names(train), modeling),
    }
    joblib.dump(model, SEGMENTER_PATH, compress=3)
    save_json(METRICS_DIR / "segmentation.json", result)
    _plot(result, Z, model)
    write_segment_report(result)
    LOGGER.info("Segments: k=%s, %s", k, {r["segment"]: f"{r['churn_rate']:.1%}" for r in result["segments"]})
    return {"result": result, "model": model, "scored": frame}


def _plot(result: dict[str, Any], Z: np.ndarray, model: BehaviourSegmenter) -> None:
    rows = sorted(result["segments"], key=lambda r: r["churn_rate"])
    fig, ax = new_figure(7.2, 3.2)
    bars = ax.barh([r["segment"] for r in rows], [r["churn_rate"] * 100 for r in rows], height=0.6,
                   color=[SEGMENT_COLORS.get(r["segment"], CATEGORICAL[-1]) for r in rows])
    ax.bar_label(bars, labels=[f"{r['churn_rate']:.1%}  ({r['share']:.0%} of customers)" for r in rows], padding=5, color=INK, fontsize=9)
    ax.set(xlabel="Churn rate (%)", xlim=(0, max(r["churn_rate"] for r in rows) * 135))
    ax.grid(axis="y", visible=False)
    save_figure(fig, "segment_churn.png")

    fig, axes = new_figure(8.0, 3.2, ncols=2)
    table = pd.DataFrame(result["k_table"])
    for ax, column, label in zip(axes, ["silhouette", "stability"], ["Silhouette (separation)", "Stability (ARI, 80% samples)"]):
        ax.plot(table["k"], table[column], color=CATEGORICAL[0], linewidth=2, marker="o")
        chosen = table[table["k"] == result["k"]]
        ax.plot(chosen["k"], chosen[column], "o", markersize=11, color=CATEGORICAL[1])
        ax.set(xlabel="Number of segments", title=label, ylim=(0, None))
    save_figure(fig, "segment_choice.png")

    centers = pd.DataFrame(model.kmeans_.cluster_centers_, columns=list(SEGMENT_FEATURES.values()))
    centers.index = [model.names_[i] for i in centers.index]
    fig, ax = new_figure(8.0, 3.2)
    limit = float(np.abs(centers.to_numpy()).max())
    ax.imshow(centers, cmap="PuOr", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(centers.shape[1]), [c.replace(" (", "\n(") for c in centers.columns])
    ax.set_yticks(range(len(centers)), centers.index)
    ax.grid(visible=False)
    for i in range(centers.shape[0]):
        for j in range(centers.shape[1]):
            value = centers.iat[i, j]
            ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=10, color="white" if abs(value) > 0.7 * limit else INK)
    save_figure(fig, "segment_profile.png")


def write_segment_report(result: dict[str, Any], path: Path = SEGMENT_REPORT_PATH) -> Path:
    ward, gain = result["ward"], result["segment_as_feature"]
    chosen = next(r for r in result["k_table"] if r["k"] == result["k"])
    helps = gain["gain"] > gain["gain_se"]
    lines = [
        "# Customer Segmentation Report",
        "",
        "> The five clustering features come from **simulated** behaviour, which is generated from the Kaggle profile "
        "(age, activity, products, balance). The segments show how the method works; the bank must refit them on real "
        "behaviour before using them.",
        "",
        "Method: winsorise at 1%/99%, log-transform the skewed counts and amounts, standardise, K-Means. "
        "Fitted on training customers; churn is not an input.",
        "",
        "## Number of segments",
        "",
        f"Rule: k = 3-6, stability of at least {MIN_STABILITY:.2f}, smallest segment at least {MIN_SEGMENT_SHARE:.0%}, then the "
        f"best silhouette. **Chosen: k = {result['k']}.**",
        "",
        "| k | Silhouette | Davies-Bouldin (lower is better) | Stability (ARI) | Smallest segment |",
        "|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {r['k']} | {r['silhouette']:.3f} | {r['davies_bouldin']:.3f} | {r['stability']:.2f} | {r['min_share']:.1%} |" for r in result["k_table"]]
    lines += [
        "",
        f"A silhouette of {chosen['silhouette']:.2f} means the groups overlap: behaviour is a continuum and the segments are a "
        f"practical way to cut it. Hierarchical clustering (Ward) with the same k agrees only partly (ARI "
        f"{ward['agreement']:.2f}; silhouette {ward['silhouette_ward']:.3f} against {ward['silhouette_kmeans']:.3f} for K-Means), "
        "so customers near a border could reasonably sit in the neighbouring segment.",
        "",
        "## Profiles",
        "",
        "Medians, except digital share, complaints and balance (means).",
        "",
        "| Segment | Customers | Churn | Share of churners | Transactions | Value (USD) | Logins | Complaints | Digital share | Age | Active |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["segments"]:
        lines.append(
            f"| **{r['segment']}** | {r['customers']:,} ({r['share']:.0%}) | {r['churn_rate']:.1%} | {r['share_of_churners']:.0%} | "
            f"{r['frequency_total']:,.0f} | {r['monetary_total']:,.0f} | {r['app_logins_total']:,.0f} | {r['complaint_count_6m']:.1f} | "
            f"{r['digital_share']:.0%} | {r['age']:.0f} | {r['active_share']:.0%} |")
    lines += ["", "## What to do for each segment", "", "| Segment | Who they are | Action | Channel | How to measure |", "|---|---|---|---|---|"]
    lines += [f"| {r['segment']} | {r['description']} | {r['action']} | {r['channel']} | {r['measure']} |" for r in result["segments"]]
    lines += ["", "## Risk score and segment together (test customers)", "",
              "The score decides **who** to contact; the segment decides **how**.", "",
              "| Segment | Customers | Above break-even | Churners reached | Precision | Net value (USD) | Net value if everyone were contacted |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['segment']} | {r['customers']:,} | {r['contacted']:,} | {r['churners_reached']:,} | {r['precision']:.1%} | "
              f"{r['net_value']:,.0f} | {r['net_value_all']:,.0f} |" for r in result["campaign"]]
    lines += ["", "## Does the segment improve the churn model?", "",
              f"PR-AUC without the segment {gain['pr_auc_without']:.4f}, with it {gain['pr_auc_with']:.4f} "
              f"(difference {gain['gain']:+.4f}, standard error {gain['gain_se']:.4f}). "
              + ("The gain is larger than its standard error; test it again on real behaviour."
                 if helps else "**No.** The segment is therefore not a model input; it is used to choose the action."), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
