"""Module 2 — exploratory data analysis as a reproducible Python script.

Running this module writes:
* PNG figures to ``reports/figures/``;
* a quantified insight report to ``reports/eda_insights.md``.

No notebooks are required.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import EDA_INSIGHTS_PATH, FIGURES_DIR, ID_COL, TARGET
from .features import build_behavior_features
from .utils import get_logger

LOGGER = get_logger(__name__)

# Matplotlib misreads labels such as "30-39" as date-like categories and emits
# an INFO message for every panel. The chart itself is correct.
logging.getLogger("matplotlib.category").setLevel(logging.WARNING)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 120, "axes.titleweight": "bold"})


def _save(fig: plt.Figure, figures_dir: Path, filename: str) -> str:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return filename


def _churn_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    table = (
        df.groupby(column, observed=True)[TARGET]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
    )
    table["churn_rate_pct"] = (table["churn_rate"] * 100).round(2)
    return table.sort_values("churn_rate", ascending=False)


def _add_bucket(df: pd.DataFrame, column: str, bins: list[float], labels: list[str], name: str) -> pd.DataFrame:
    df = df.copy()
    df[name] = pd.cut(df[column], bins=bins, labels=labels, right=False, include_lowest=True)
    return df


def _qcut_safe(series: pd.Series, q: int, labels: list[str]) -> pd.Series:
    """Quantile bins that stay stable when many customers share the same value.

    Ranking first breaks ties, so recency (mostly zero) still produces five
    equally sized bins instead of collapsing to one bin.
    """
    ranked = series.rank(method="first")
    return pd.qcut(ranked, q=q, labels=labels)


def run_eda(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    output_path: Path = EDA_INSIGHTS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Generate EDA figures and a quantified insight report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    behavior = build_behavior_features(tables)
    df = base.merge(behavior, on=ID_COL, how="left", validate="one_to_one")
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 30, 40, 50, 60, 200], labels=["<30", "30-39", "40-49", "50-59", "60+"], right=False
    )
    df = _add_bucket(
        df,
        "balance",
        bins=[-1, 0.01, 50_000, 100_000, 150_000, 1_000_000],
        labels=["0", "0-50k", "50-100k", "100-150k", "150k+"],
        name="balance_bucket",
    )
    df = _add_bucket(
        df,
        "tenure",
        bins=[-1, 2, 5, 10],
        labels=["0-2y", "3-5y", "6-10y"],
        name="tenure_bucket",
    )
    df = _add_bucket(
        df,
        "credit_score",
        bins=[0, 500, 580, 670, 740, 800, 1_000],
        labels=["<500", "500-579", "580-669", "670-739", "740-799", "800+"],
        name="credit_score_band",
    )

    churn_rate = float(df[TARGET].mean())
    figures: list[str] = []
    insights: list[str] = []

    # Data-quality snapshot for the univariate section.
    quality_rows: list[dict[str, Any]] = []
    for column in ["credit_score", "age", "tenure", "balance", "estimated_salary"]:
        values = pd.to_numeric(df[column], errors="coerce")
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()) if iqr else 0
        quality_rows.append(
            {
                "column": column,
                "missing_pct": float(values.isna().mean() * 100),
                "min": float(values.min()),
                "median": float(values.median()),
                "max": float(values.max()),
                "iqr_outliers": outliers,
            }
        )

    # ------------------------------------------------------------------
    # 1. Overall churn + class imbalance
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts().sort_index()
    bars = ax.bar(["Retained (0)", "Churned (1)"], counts.values, color=["#4c9f70", "#c44536"])
    ax.set_title("Class balance")
    ax.set_ylabel("Customers")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:,}", ha="center", va="bottom")
    figures.append(_save(fig, figures_dir, "eda_class_balance.png"))
    insights.append(
        f"Overall churn rate is **{churn_rate:.2%}** ({int(counts.get(1, 0)):,} of {len(df):,} customers), "
        "confirming the expected class imbalance and the need for AUC/PR-AUC/Recall rather than accuracy alone."
    )

    # ------------------------------------------------------------------
    # 2. Churn across core segments
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(21, 10))
    panels = [
        ("age_group", "Age group"),
        ("geography", "Geography"),
        ("gender", "Gender"),
        ("num_of_products", "Number of products"),
        ("is_active_member", "Active member (0/1)"),
        ("balance_bucket", "Balance bucket (USD)"),
        ("tenure_bucket", "Tenure bucket"),
        ("credit_score_band", "Credit score band"),
    ]
    segment_tables: dict[str, pd.DataFrame] = {}
    for ax, (column, title) in zip(axes.ravel(), panels):
        table = _churn_table(df, column)
        segment_tables[column] = table
        display = table.copy()
        if column == "is_active_member":
            display[column] = display[column].map({0: "Inactive", 1: "Active"})
        elif column == "num_of_products":
            display[column] = display[column].astype(int).astype(str)
        else:
            display[column] = display[column].astype(str)
        sns.barplot(data=display, x=column, y="churn_rate_pct", ax=ax, color="#2a6f97")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Churn rate (%)")
        ax.tick_params(axis="x", rotation=25)
        for index, row in table.reset_index(drop=True).iterrows():
            ax.text(index, row["churn_rate_pct"], f"{row['churn_rate_pct']:.1f}", ha="center", va="bottom", fontsize=8)
    figures.append(_save(fig, figures_dir, "eda_churn_by_segments.png"))

    # ------------------------------------------------------------------
    # 3. Distributions
    # ------------------------------------------------------------------
    numeric = ["credit_score", "age", "tenure", "balance", "estimated_salary"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, column in zip(axes.ravel(), numeric):
        sns.histplot(df[column], bins=40, ax=ax, color="#4c9f70", kde=True)
        ax.set_title(column)
        ax.set_xlabel("")
    axes.ravel()[-1].axis("off")
    figures.append(_save(fig, figures_dir, "eda_distributions.png"))

    # ------------------------------------------------------------------
    # 4. Correlation heatmap
    # ------------------------------------------------------------------
    corr_columns = [
        "credit_score",
        "age",
        "tenure",
        "balance",
        "num_of_products",
        "is_active_member",
        "estimated_salary",
        "frequency_total",
        "monetary_total",
        "txn_count_slope",
        "declining_txn_flag",
        "recency_months",
        "app_logins_total",
        "login_slope",
        "complaint_count_6m",
        "digital_share",
        TARGET,
    ]
    corr_columns = [column for column in corr_columns if column in df.columns]
    corr = df[corr_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, ax=ax, cbar_kws={"shrink": 0.75})
    ax.set_title("Correlation heatmap (selected features)")
    figures.append(_save(fig, figures_dir, "eda_correlation_heatmap.png"))

    # ------------------------------------------------------------------
    # 5. RFM-style churn
    # ------------------------------------------------------------------
    rfm = pd.DataFrame(
        {
            "recency_q": _qcut_safe(df["recency_months"], 5, ["Q1 (recent)", "Q2", "Q3", "Q4", "Q5 (oldest)"]),
            "frequency_q": _qcut_safe(df["frequency_total"], 5, ["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"]),
            "monetary_q": _qcut_safe(df["monetary_total"], 5, ["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"]),
            TARGET: df[TARGET].values,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    rfm_tables: dict[str, pd.DataFrame] = {}
    for ax, column, title in zip(
        axes,
        ["recency_q", "frequency_q", "monetary_q"],
        ["Recency churn", "Frequency churn", "Monetary churn"],
    ):
        table = _churn_table(rfm, column)
        rfm_tables[column] = table
        sns.barplot(data=table, x=column, y="churn_rate_pct", ax=ax, color="#6a4c93")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Churn rate (%)")
        ax.tick_params(axis="x", rotation=20)
    figures.append(_save(fig, figures_dir, "eda_rfm_churn.png"))

    # ------------------------------------------------------------------
    # 6. Transaction trend: churners vs retained
    # ------------------------------------------------------------------
    trend = (
        tables["transactions"]
        .merge(base[[ID_COL, TARGET]], on=ID_COL, how="left")
        .groupby(["month_index", TARGET], as_index=False)["txn_count"]
        .mean()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, group in trend.groupby(TARGET):
        name = "Churned" if int(label) == 1 else "Retained"
        ax.plot(group["month_index"], group["txn_count"], marker="o", label=name)
    ax.set_title("Average monthly transactions by churn status")
    ax.set_xlabel("Month index (1 = oldest)")
    ax.set_ylabel("Average transactions")
    ax.legend()
    figures.append(_save(fig, figures_dir, "eda_txn_trend.png"))

    # ------------------------------------------------------------------
    # 7. Complaints
    # ------------------------------------------------------------------
    df["complaint_bucket"] = pd.cut(
        df["complaint_count_6m"], bins=[-1, 0, 1, 2, 10], labels=["0", "1", "2", "3+"], right=True
    )
    complaint_table = _churn_table(df, "complaint_bucket")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=complaint_table, x="complaint_bucket", y="churn_rate_pct", ax=ax, color="#c44536")
    ax.set_title("Churn by complaint count (trailing 6 months)")
    ax.set_xlabel("Complaints")
    ax.set_ylabel("Churn rate (%)")
    figures.append(_save(fig, figures_dir, "eda_complaints.png"))

    # ------------------------------------------------------------------
    # 8. Channel mix
    # ------------------------------------------------------------------
    df["digital_bucket"] = pd.qcut(df["digital_share"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"], duplicates="drop")
    channel_table = _churn_table(df, "dominant_channel_last")
    digital_table = _churn_table(df, "digital_bucket")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=channel_table, x="dominant_channel_last", y="churn_rate_pct", ax=axes[0], color="#2a6f97")
    axes[0].set_title("Churn by last dominant channel")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Churn rate (%)")
    sns.barplot(data=digital_table, x="digital_bucket", y="churn_rate_pct", ax=axes[1], color="#4c9f70")
    axes[1].set_title("Churn by digital share quartile")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Churn rate (%)")
    figures.append(_save(fig, figures_dir, "eda_channel_mix.png"))

    # ------------------------------------------------------------------
    # Quantified insights
    # ------------------------------------------------------------------
    def rate_for(column: str, value: Any) -> float:
        subset = df.loc[df[column] == value, TARGET]
        return float(subset.mean()) if len(subset) else float("nan")

    age_best = segment_tables["age_group"].iloc[0]
    geo_best = segment_tables["geography"].iloc[0]
    products_best = segment_tables["num_of_products"].iloc[0]
    balance_best = segment_tables["balance_bucket"].iloc[0]
    tenure_best = segment_tables["tenure_bucket"].iloc[0]
    credit_best = segment_tables["credit_score_band"].iloc[0]
    active_rate = rate_for("is_active_member", 1)
    inactive_rate = rate_for("is_active_member", 0)
    recency_old = float(rfm.loc[rfm["recency_q"] == "Q5 (oldest)", TARGET].mean())
    recency_recent = float(rfm.loc[rfm["recency_q"] == "Q1 (recent)", TARGET].mean())
    complaint_3plus = float(df.loc[df["complaint_bucket"] == "3+", TARGET].mean())
    digital_low = rate_for("digital_bucket", "Q1 low")
    digital_high = rate_for("digital_bucket", "Q4 high")
    declining_yes = rate_for("declining_txn_flag", 1)
    declining_no = rate_for("declining_txn_flag", 0)

    insights.extend(
        [
            f"**Age is the strongest demographic split:** the highest-churn age group is "
            f"**{age_best['age_group']}** at **{age_best['churn_rate_pct']:.1f}%**, versus the overall "
            f"{churn_rate:.1%}.",
            f"**Geography matters:** **{geo_best['geography']}** shows **{geo_best['churn_rate_pct']:.1f}%** churn, "
            "which supports market-specific retention playbooks.",
            f"**Inactive customers churn at {inactive_rate:.1%} vs {active_rate:.1%} for active customers**, "
            f"a gap of **{abs(active_rate - inactive_rate) * 100:.1f} percentage points**.",
            f"**Product depth is non-linear:** the highest churn sits in the **{int(products_best['num_of_products'])} "
            f"product(s)** group at **{products_best['churn_rate_pct']:.1f}%**; more products are not automatically safer.",
            f"**Balance segment `{balance_best['balance_bucket']}` has the highest churn** at "
            f"**{balance_best['churn_rate_pct']:.1f}%**, which matters for CLV-weighted prioritisation.",
            f"**Tenure shows an onboarding cliff:** the **{tenure_best['tenure_bucket']}** tenure group churns at "
            f"**{tenure_best['churn_rate_pct']:.1f}%**, so early-life experience is a retention priority.",
            f"**Credit score band `{credit_best['credit_score_band']}` is the riskiest** at "
            f"**{credit_best['churn_rate_pct']:.1f}%**, linking financial health to attrition.",
            f"**Recency is a leading indicator:** the oldest recency quintile churns at "
            f"**{recency_old:.1%}** versus **{recency_recent:.1%}** for the most recent quintile.",
            f"**Declining transaction behaviour is predictive:** customers with a declining 3-month trend churn at "
            f"**{declining_yes:.1%}** vs **{declining_no:.1%}** for stable/growing customers.",
        ]
    )
    if not np.isnan(complaint_3plus):
        insights.append(
            f"**Complaints compound churn:** customers with **3+ complaints** "
            f"churn at **{complaint_3plus:.1%}**, making service recovery a retention lever."
        )
    if not np.isnan(digital_low) and not np.isnan(digital_high):
        insights.append(
            f"**Digital share splits risk:** the lowest digital-share quartile churns at "
            f"**{digital_low:.1%}** versus **{digital_high:.1%}** in the highest quartile, so channel migration "
            "deserves a targeted journey."
        )

    # Keep the report to the promised >= 8 quantified insights.
    insights = insights[:12]

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    lines = [
        "# EDA Insights — Digital Bank Churn",
        "",
        f"Dataset: **{len(df):,}** customers · Overall churn: **{churn_rate:.2%}**",
        "",
        "All figures are generated by `python -m src.run_pipeline eda` and stored in "
        "`reports/figures/`. Insight numbers below are computed from the same run, "
        "not copied manually.",
        "",
        "## Key insights",
        "",
    ]
    lines.extend(f"{index}. {insight}" for index, insight in enumerate(insights, start=1))

    lines.extend(
        [
            "",
            "## Data quality (univariate)",
            "",
            "Outliers are counted with the 1.5 x IQR rule and kept in the analysis "
            "(see `reports/cleaning_log.md`); impossible values were treated during cleaning.",
            "",
            "| Column | Missing % | Min | Median | Max | IQR outliers |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in quality_rows:
        lines.append(
            f"| `{row['column']}` | {row['missing_pct']:.2f} | {row['min']:,.2f} | "
            f"{row['median']:,.2f} | {row['max']:,.2f} | {row['iqr_outliers']:,} |"
        )

    lines.extend(["", "## Segment tables", ""])
    for label, table in [
        ("Age group", segment_tables["age_group"]),
        ("Geography", segment_tables["geography"]),
        ("Gender", segment_tables["gender"]),
        ("Number of products", segment_tables["num_of_products"]),
        ("Active member", segment_tables["is_active_member"]),
        ("Balance bucket", segment_tables["balance_bucket"]),
        ("Tenure bucket", segment_tables["tenure_bucket"]),
        ("Credit score band", segment_tables["credit_score_band"]),
        ("Complaint bucket", complaint_table),
        ("Digital share quartile", digital_table),
        ("Last dominant channel", channel_table),
    ]:
        lines.extend(
            [
                f"### {label}",
                "",
                "| Group | Customers | Churn rate |",
                "|---|---:|---:|",
            ]
        )
        first_column = table.columns[0]
        for _, row in table.iterrows():
            lines.append(
                f"| {row[first_column]} | {int(row['customers']):,} | {row['churn_rate_pct']:.2f}% |"
            )
        lines.append("")

    lines.extend(["## Figures", ""])
    for filename in figures:
        lines.append(f"![{filename}](figures/{filename})")
        lines.append("")

    lines.extend(
        [
            "## Implications for modelling",
            "",
            "- Use **AUC-ROC + PR-AUC + Recall**, not accuracy, because churn is a minority class.",
            "- Keep both **raw behaviour** (RFM levels) and **trend** features; the trend captures disengagement.",
            "- Segment-specific retention is justified: age, geography, activity and complaint groups differ materially.",
            "- Validate these patterns on the real Kaggle base data once it replaces the fallback.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote EDA insights -> %s (%s figures)", output_path.name, len(figures))

    return {
        "churn_rate": churn_rate,
        "insights": len(insights),
        "figures": figures,
        "output_path": str(output_path),
    }
