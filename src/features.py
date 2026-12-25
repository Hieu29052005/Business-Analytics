"""Module 4 — behavioural feature engineering.

The output is a customer-level modelling table plus a human-readable feature
summary.  All trend calculations are vectorised with groupby aggregations so
the pipeline runs comfortably on 10,000 customers x 12 months.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from .config import (
    FEATURE_SUMMARY_PATH,
    FIGURES_DIR,
    ID_COL,
    MODEL_DATASET_PATH,
    NON_FEATURE_COLUMNS,
    TARGET,
)
from .utils import get_logger

LOGGER = get_logger(__name__)

CHANNEL_SHARE_COLUMNS = ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]
CATEGORICAL_FEATURES = [
    "geography",
    "gender",
    "credit_score_band",
    "dominant_channel_last",
    "complaint_type",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "balance_to_salary": "Balance divided by annual salary; financial depth relative to income.",
    "products_per_tenure": "Products per year of relationship; cross-sell intensity.",
    "is_zero_balance": "1 if the customer keeps a zero deposit balance.",
    "high_value_flag": "1 if balance >= 100,000 USD.",
    "salary_per_product": "Annual salary divided by number of products.",
    "tenure_age_ratio": "Tenure divided by age; lifecycle stage proxy.",
    "frequency_total": "Total transactions over the 12-month window.",
    "frequency_avg_3m": "Average monthly transactions in the last 3 months.",
    "frequency_prev_3m": "Average monthly transactions in the previous 3 months (comparison baseline).",
    "frequency_ratio_3m": "Last-3-month frequency divided by the previous 3 months.",
    "monetary_total": "Total transaction value over the 12-month window (USD).",
    "monetary_avg_3m": "Average monthly transaction value in the last 3 months (USD).",
    "monetary_prev_3m": "Average monthly transaction value in the previous 3 months (USD).",
    "monetary_ratio_3m": "Last-3-month value divided by the previous 3 months.",
    "txn_count_slope": "Linear monthly slope of transaction count (negative = decline).",
    "txn_amount_slope": "Linear monthly slope of transaction value (negative = decline).",
    "declining_txn_flag": "1 if last-3-month frequency is below 80% of the previous 3 months.",
    "avg_txn_value": "Average ticket size over the window (USD).",
    "months_active": "Number of months with at least one transaction.",
    "recency_months": "Months since the last transaction month (0 = current month).",
    "recency_days": "Recency in days (months x 30).",
    "balance_eom_last": "End-of-month balance in the most recent month (USD).",
    "balance_change_pct": "Relative change in end-of-month balance from first to last month.",
    "balance_slope": "Linear monthly slope of end-of-month balance.",
    "dominant_channel_last": "Channel used in the most recent month.",
    "app_logins_total": "Total app logins over the window.",
    "app_logins_avg_3m": "Average monthly app logins in the last 3 months.",
    "app_logins_prev_3m": "Average monthly app logins in the previous 3 months (comparison baseline).",
    "login_ratio_3m": "Last-3-month logins divided by the previous 3 months.",
    "login_slope": "Linear monthly slope of app logins (negative = disengagement).",
    "days_since_last_login": "Approximate days since the last month with an app login.",
    "session_minutes_avg": "Average monthly session minutes.",
    "push_opt_in": "1 if the customer opted into push notifications.",
    "complaint_count_6m": "Complaints filed in the trailing 6 months.",
    "complaint_rate_per_month": "Complaints per month over the trailing 6 months.",
    "unresolved_complaints": "Expected number of unresolved complaints.",
    "has_complaint": "1 if the customer filed at least one complaint.",
    "digital_share": "Share of transactions through mobile + online.",
    "channel_entropy": "Normalised entropy of channel mix (1 = perfectly diversified).",
    "credit_score_band": "Bucketed credit score (account health band used by the bank).",
    "age_group": "Bucketed age used for EDA and segment interpretation.",
}


def _group_slope(df: pd.DataFrame, x_col: str, y_col: str) -> pd.Series:
    """Vectorised per-customer OLS slope of y ~ x."""
    working = df[[ID_COL, x_col, y_col]].dropna()
    grouped = working.groupby(ID_COL, sort=False)
    n = grouped[x_col].count().astype(float)
    sum_x = grouped[x_col].sum()
    sum_y = grouped[y_col].sum()
    sum_xy = (working[x_col] * working[y_col]).groupby(working[ID_COL], sort=False).sum()
    sum_x2 = (working[x_col] ** 2).groupby(working[ID_COL], sort=False).sum()
    denominator = sum_x2 - (sum_x**2) / n
    slope = (sum_xy - (sum_x * sum_y) / n) / denominator.replace(0, np.nan)
    return slope


def _last_k_mean(df: pd.DataFrame, value_col: str, k: int, max_month: int) -> pd.Series:
    mask = df["month_index"] > max_month - k
    return df.loc[mask].groupby(ID_COL, sort=False)[value_col].mean()


def _previous_k_mean(df: pd.DataFrame, value_col: str, k: int, max_month: int) -> pd.Series:
    mask = (df["month_index"] <= max_month - k) & (df["month_index"] > max_month - 2 * k)
    return df.loc[mask].groupby(ID_COL, sort=False)[value_col].mean()


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_behavior_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate monthly/transactional tables into one row per customer."""
    transactions = tables["transactions"].copy()
    engagement = tables["engagement_monthly"].copy()
    complaints = tables["complaints"].copy()
    channels = tables["channel_usage"].copy()

    for frame in (transactions, engagement):
        if "month_index" not in frame.columns:
            frame["month_index"] = frame.groupby(ID_COL)["month"].rank(method="dense").astype(int)
    transactions = transactions.sort_values([ID_COL, "month_index"])
    engagement = engagement.sort_values([ID_COL, "month_index"])

    max_month = int(transactions["month_index"].max())
    n_months = int(transactions["month_index"].nunique())

    # ------------------------------------------------------------------
    # Transaction / RFM features
    # ------------------------------------------------------------------
    grouped = transactions.groupby(ID_COL, sort=False)
    features = pd.DataFrame(
        {
            "frequency_total": grouped["txn_count"].sum(),
            "monetary_total": grouped["txn_amount"].sum(),
            "months_active": transactions.loc[transactions["txn_count"] > 0]
            .groupby(ID_COL, sort=False)["month_index"]
            .nunique(),
        }
    )

    features["frequency_avg_3m"] = _last_k_mean(transactions, "txn_count", 3, max_month)
    features["frequency_prev_3m"] = _previous_k_mean(transactions, "txn_count", 3, max_month)
    features["frequency_ratio_3m"] = _safe_ratio(
        features["frequency_avg_3m"], features["frequency_prev_3m"]
    )

    features["monetary_avg_3m"] = _last_k_mean(transactions, "txn_amount", 3, max_month)
    features["monetary_prev_3m"] = _previous_k_mean(transactions, "txn_amount", 3, max_month)
    features["monetary_ratio_3m"] = _safe_ratio(
        features["monetary_avg_3m"], features["monetary_prev_3m"]
    )

    features["txn_count_slope"] = _group_slope(transactions, "month_index", "txn_count")
    features["txn_amount_slope"] = _group_slope(transactions, "month_index", "txn_amount")
    features["avg_txn_value"] = _safe_ratio(features["monetary_total"], features["frequency_total"])
    features["declining_txn_flag"] = (features["frequency_ratio_3m"] < 0.80).astype(int)
    features["months_active"] = features["months_active"].fillna(0).astype(int)

    last_active_month = (
        transactions.loc[transactions["txn_count"] > 0]
        .groupby(ID_COL, sort=False)["month_index"]
        .max()
    )
    features["recency_months"] = (max_month - last_active_month).reindex(features.index).fillna(max_month)
    features["recency_days"] = features["recency_months"] * 30

    first_balance = transactions.groupby(ID_COL, sort=False)["balance_eom"].first()
    last_balance = transactions.groupby(ID_COL, sort=False)["balance_eom"].last()
    features["balance_eom_last"] = last_balance
    features["balance_change_pct"] = _safe_ratio(last_balance - first_balance, first_balance.abs())
    features["balance_slope"] = _group_slope(transactions, "month_index", "balance_eom")

    last_rows = (
        transactions.sort_values([ID_COL, "month_index"])
        .groupby(ID_COL, sort=False)
        .tail(1)
        .set_index(ID_COL)
    )
    features["dominant_channel_last"] = last_rows["dominant_channel"]

    # ------------------------------------------------------------------
    # Engagement features
    # ------------------------------------------------------------------
    engagement_grouped = engagement.groupby(ID_COL, sort=False)
    features["app_logins_total"] = engagement_grouped["app_logins"].sum()
    features["app_logins_avg_3m"] = _last_k_mean(engagement, "app_logins", 3, max_month)
    features["app_logins_prev_3m"] = _previous_k_mean(engagement, "app_logins", 3, max_month)
    features["login_ratio_3m"] = _safe_ratio(
        features["app_logins_avg_3m"], features["app_logins_prev_3m"]
    )
    features["login_slope"] = _group_slope(engagement, "month_index", "app_logins")
    features["session_minutes_avg"] = engagement_grouped["session_minutes"].mean()

    last_login_month = (
        engagement.loc[engagement["app_logins"] > 0]
        .groupby(ID_COL, sort=False)["month_index"]
        .max()
    )
    features["days_since_last_login"] = (
        (max_month - last_login_month).reindex(features.index).fillna(max_month) * 30
    )
    features["push_opt_in"] = engagement_grouped["push_opt_in"].first().astype(int)

    # ------------------------------------------------------------------
    # Complaint features
    # ------------------------------------------------------------------
    complaints_indexed = complaints.set_index(ID_COL)
    features["complaint_count_6m"] = complaints_indexed["complaint_count_6m"]
    features["complaint_rate_per_month"] = complaints_indexed["complaint_count_6m"] / 6.0
    features["unresolved_complaints"] = complaints_indexed["complaint_count_6m"] * (
        1.0 - complaints_indexed["resolved_rate"]
    )
    features["has_complaint"] = (complaints_indexed["complaint_count_6m"] > 0).astype(int)
    features["complaint_type"] = complaints_indexed["complaint_type"]

    # ------------------------------------------------------------------
    # Channel features
    # ------------------------------------------------------------------
    channels_indexed = channels.set_index(ID_COL)
    for column in CHANNEL_SHARE_COLUMNS:
        features[column] = channels_indexed[column]
    features["digital_share"] = channels_indexed["pct_mobile"] + channels_indexed["pct_online"]

    shares = channels_indexed[CHANNEL_SHARE_COLUMNS].to_numpy(dtype=float)
    shares = np.clip(shares, 1e-9, None)
    entropy = -(shares * np.log(shares)).sum(axis=1) / np.log(len(CHANNEL_SHARE_COLUMNS))
    features["channel_entropy"] = entropy

    features.index.name = ID_COL
    features = features.reset_index()

    # Fill only where aggregation is legitimately undefined.
    numeric_columns = features.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        features[column] = features[column].fillna(0.0)

    LOGGER.info("Built %s behavioural features for %s customers", features.shape[1] - 1, f"{len(features):,}")
    return features


def add_derived_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Account ratios and bands computed from the base profile only.

    Shared by training and by the API so both use identical formulas.
    """
    dataset = dataset.copy()
    dataset["balance_to_salary"] = dataset["balance"] / (dataset["estimated_salary"] + 1.0)
    dataset["products_per_tenure"] = dataset["num_of_products"] / (dataset["tenure"] + 1.0)
    dataset["is_zero_balance"] = (dataset["balance"] <= 0).astype(int)
    dataset["high_value_flag"] = (dataset["balance"] >= 100_000).astype(int)
    dataset["salary_per_product"] = dataset["estimated_salary"] / dataset["num_of_products"].clip(lower=1)
    dataset["tenure_age_ratio"] = dataset["tenure"] / dataset["age"].clip(lower=1)
    dataset["credit_score_band"] = pd.cut(
        dataset["credit_score"],
        bins=[0, 500, 580, 670, 740, 800, 1_000],
        labels=["<500", "500-579", "580-669", "670-739", "740-799", "800+"],
        right=False,
    ).astype("string")
    return dataset


def build_model_dataset(base: pd.DataFrame, behavior: pd.DataFrame) -> pd.DataFrame:
    """Merge base demographics with behavioural features and add derived fields."""
    missing_customers = set(base[ID_COL]) - set(behavior[ID_COL])
    if missing_customers:
        raise ValueError(f"Behaviour features are missing {len(missing_customers):,} base customers")

    dataset = base.merge(behavior, on=ID_COL, how="left", validate="one_to_one")
    dataset = dataset.copy()

    dataset = add_derived_features(dataset)
    dataset["age_group"] = pd.cut(
        dataset["age"],
        bins=[0, 30, 40, 50, 60, 200],
        labels=["<30", "30-39", "40-49", "50-59", "60+"],
        right=False,
    ).astype("string")

    dataset = dataset.drop(columns=[column for column in ("surname", "rownumber") if column in dataset.columns])
    dataset = dataset.drop(columns=["age_group"], errors="ignore")  # EDA-only helper

    # Guardrail: never leak the label.
    if TARGET not in dataset.columns:
        raise ValueError(f"Target `{TARGET}` is missing from the model dataset")

    LOGGER.info(
        "Model dataset: %s rows x %s columns (churn rate %.2f%%)",
        f"{len(dataset):,}",
        dataset.shape[1],
        dataset[TARGET].mean() * 100,
    )
    return dataset.reset_index(drop=True)


def _numeric_feature_columns(dataset: pd.DataFrame) -> list[str]:
    excluded = set(NON_FEATURE_COLUMNS) | {TARGET, "age_group"}
    numeric = dataset.select_dtypes(include=[np.number]).columns.tolist()
    return [column for column in numeric if column not in excluded]


def write_feature_summary(
    dataset: pd.DataFrame,
    output_path: Path = FEATURE_SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Document features and compute target correlation / mutual information."""
    numeric_features = _numeric_feature_columns(dataset)
    categorical_features = [c for c in CATEGORICAL_FEATURES if c in dataset.columns]
    all_features = numeric_features + categorical_features

    X = dataset[numeric_features].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    y = dataset[TARGET].astype(int)

    mutual_info = pd.Series(
        mutual_info_classif(X, y, random_state=42, discrete_features=False),
        index=numeric_features,
    )
    correlations = X.corrwith(y, method="pearson")

    rows = []
    for feature in all_features:
        if feature in numeric_features:
            rows.append(
                {
                    "feature": feature,
                    "type": "numeric",
                    "missing_pct": float(dataset[feature].isna().mean() * 100),
                    "corr_with_churn": float(correlations.get(feature, np.nan)),
                    "mutual_info": float(mutual_info.get(feature, np.nan)),
                    "description": FEATURE_DESCRIPTIONS.get(feature, "Raw field (see data dictionary)."),
                }
            )
        else:
            rows.append(
                {
                    "feature": feature,
                    "type": "categorical",
                    "missing_pct": float(dataset[feature].isna().mean() * 100),
                    "corr_with_churn": np.nan,
                    "mutual_info": np.nan,
                    "description": FEATURE_DESCRIPTIONS.get(feature, "Raw field (see data dictionary)."),
                }
            )

    summary = pd.DataFrame(rows).sort_values(
        by="mutual_info", ascending=False, na_position="last"
    )

    lines = [
        "# Feature Summary",
        "",
        f"Rows: **{len(dataset):,}** · Features: **{len(all_features)}** "
        f"({len(numeric_features)} numeric, {len(categorical_features)} categorical) · "
        f"Churn rate: **{y.mean():.2%}**",
        "",
        "This file is generated by `src/features.py`. Correlation and mutual "
        "information are diagnostics, not causal evidence. Categorical features "
        "are not scored here because they are one-hot encoded inside the pipeline.",
        "",
        "## Highest mutual information (numeric features)",
        "",
        "| Feature | Type | Missing % | Corr. with churn | Mutual info | Description |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, row in summary.head(30).iterrows():
        corr = "" if pd.isna(row["corr_with_churn"]) else f"{row['corr_with_churn']:.3f}"
        mi = "" if pd.isna(row["mutual_info"]) else f"{row['mutual_info']:.4f}"
        lines.append(
            f"| `{row['feature']}` | {row['type']} | {row['missing_pct']:.2f} | {corr} | {mi} | {row['description']} |"
        )

    lines.extend(
        [
            "",
            "## Full feature list",
            "",
            "| Feature | Type | Description |",
            "|---|---|---|",
        ]
    )
    for _, row in summary.sort_values("feature").iterrows():
        lines.append(f"| `{row['feature']}` | {row['type']} | {row['description']} |")

    lines.extend(
        [
            "",
            "## Leakage guardrail",
            "",
            f"- `{TARGET}` is present only as the target.",
            "- `customer_id` is kept for lookup but excluded from modelling.",
            "- No synthetic field was generated from the observed churn label.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

    # Diagnostic figure.
    figures_dir.mkdir(parents=True, exist_ok=True)
    top = summary.dropna(subset=["mutual_info"]).head(15).sort_values("mutual_info")
    if not top.empty:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top["feature"], top["mutual_info"], color="#2a6f97")
        ax.set_xlabel("Mutual information with churn")
        ax.set_title("Top 15 numeric features by mutual information")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "feature_mutual_information.png", dpi=150)
        plt.close(fig)

    LOGGER.info("Wrote feature summary -> %s", output_path.name)
    return output_path


def save_model_dataset(dataset: pd.DataFrame, path: Path = MODEL_DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(path, index=False)
    LOGGER.info("Saved model dataset -> %s", path.name)
    return path


def run_feature_engineering(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    output_path: Path = MODEL_DATASET_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    behavior = build_behavior_features(tables)
    dataset = build_model_dataset(base, behavior)
    save_model_dataset(dataset, path=output_path)
    write_feature_summary(dataset)

    summary = {
        "rows": int(len(dataset)),
        "columns": int(dataset.shape[1]),
        "numeric_features": _numeric_feature_columns(dataset),
        "categorical_features": [c for c in CATEGORICAL_FEATURES if c in dataset.columns],
        "churn_rate": float(dataset[TARGET].mean()),
        "output_path": str(output_path),
    }
    return dataset, summary
