"""Module 3 — does the cleaning code actually work?

The Kaggle file and the generated tables arrive clean, so the before/after log
alone cannot show that a rule works. This module plants known defects in a
**copy** of the data, runs the production cleaning functions on it and measures
what was repaired. Nothing here is written back to the project data.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import ID_COL, RANDOM_SEED, TARGET, VALID_RANGES
from .data_generation import CHANNELS, GEOGRAPHIES, NO_CHANNEL
from .utils import get_logger

LOGGER = get_logger(__name__)

SHARES = ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]
Frames = dict[str, pd.DataFrame]


def _outside(column: str) -> Callable[[pd.DataFrame], int]:
    low, high = VALID_RANGES[column]
    return lambda df: int((~df[column].between(low, high)).sum())


# (table, defect, treatment, how many cells or rows still violate the rule)
CHECKS: list[tuple[str, str, str, Callable[[pd.DataFrame], int]]] = [
    ("base", "Impossible age", "set to missing, median", _outside("age")),
    ("base", "Negative balance", "set to missing, median", _outside("balance")),
    ("base", "Missing credit score", "median", _outside("credit_score")),
    ("base", "Country spelling and case", "trim + title case", lambda d: int((~d["geography"].isin(GEOGRAPHIES)).sum())),
    ("base", "Unknown gender code", "set to missing, mode", lambda d: int((~d["gender"].isin(["Male", "Female"])).sum())),
    ("base", "Duplicate customer", "keep first row", lambda d: int(d[ID_COL].duplicated().sum())),
    ("transactions", "Duplicate customer-month", "keep first row", lambda d: int(d.duplicated([ID_COL, "month"]).sum())),
    ("transactions", "Negative amount", "clip to 0", lambda d: int((d["txn_amount"] < 0).sum())),
    ("transactions", "Unknown channel", "default to mobile", lambda d: int((~d["dominant_channel"].isin([*CHANNELS, NO_CHANNEL])).sum())),
    ("engagement_monthly", "Missing login count", "0 logins", lambda d: int(d["app_logins"].isna().sum())),
    ("complaints", "Resolved rate above 1", "clip to 1", lambda d: int((d["resolved_rate"] > 1).sum())),
    ("complaints", "Customer not in base", "drop row", lambda d: int((d[ID_COL] < 0).sum())),
    ("channel_usage", "Shares do not sum to 1", "renormalise", lambda d: int((~np.isclose(d[SHARES].sum(axis=1), 1, atol=1e-3)).sum())),
]


def inject_defects(base: pd.DataFrame, tables: Frames, seed: int = RANDOM_SEED, rate: float = 0.01) -> Frames:
    """Return copies of every table with about ``rate`` of rows damaged per defect."""
    rng = np.random.default_rng(seed)
    frames = {"base": base.reset_index(drop=True).copy()}
    frames.update({name: table.reset_index(drop=True).copy() for name, table in tables.items()})

    def pick(name: str) -> np.ndarray:
        size = len(frames[name])
        return rng.choice(size, max(1, int(size * rate)), replace=False)

    b = frames["base"]
    for column in ("age", "balance", "credit_score"):
        b[column] = b[column].astype(float)
    b.loc[pick("base"), "age"] = 180
    b.loc[pick("base"), "balance"] = -500.0
    b.loc[pick("base"), "credit_score"] = np.nan
    b["geography"] = b["geography"].astype(object)
    b["gender"] = b["gender"].astype(object)
    rows = pick("base")
    b.loc[rows, "geography"] = "  " + b.loc[rows, "geography"].str.upper() + " "
    b.loc[pick("base"), "gender"] = "X"

    t = frames["transactions"]
    t["dominant_channel"] = t["dominant_channel"].astype(object)
    rows = pick("transactions")
    t.loc[rows, "txn_amount"] = -(t.loc[rows, "txn_amount"] + 1)
    t.loc[pick("transactions"), "dominant_channel"] = "fax"
    e = frames["engagement_monthly"]
    e["app_logins"] = e["app_logins"].astype(float)
    e.loc[pick("engagement_monthly"), "app_logins"] = np.nan
    c = frames["complaints"]
    c.loc[pick("complaints"), "resolved_rate"] = 1.7
    frames["channel_usage"].loc[pick("channel_usage"), SHARES] *= 1.5

    # Row-level defects last, so the copies carry the same values as the originals.
    frames["base"] = pd.concat([b, b.loc[pick("base")]], ignore_index=True)
    frames["transactions"] = pd.concat([t, t.loc[pick("transactions")]], ignore_index=True)
    orphans = c.loc[pick("complaints")].assign(**{ID_COL: lambda d: -np.arange(1, len(d) + 1)})
    frames["complaints"] = pd.concat([c, orphans], ignore_index=True)
    return frames


def _kpis(base: pd.DataFrame, tables: Frames) -> dict[str, float]:
    return {
        "Customers": float(len(base)),
        "Churn rate (%)": float(base[TARGET].mean() * 100),
        "Mean age": float(base["age"].mean()),
        "Mean balance (USD)": float(base["balance"].mean()),
        "Total transaction value (USD m)": float(tables["transactions"]["txn_amount"].sum() / 1e6),
    }


def run_cleaning_check(base: pd.DataFrame, tables: Frames, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Damage a copy, clean it with the production code and compare."""
    from .cleaning import clean_base, clean_synthetic

    dirty = inject_defects(base, tables, seed=seed)
    dirty_tables = {name: dirty[name] for name in tables}
    fixed_base, _ = clean_base(dirty["base"])
    fixed_tables, _ = clean_synthetic(dirty_tables, set(fixed_base[ID_COL]))
    fixed = {"base": fixed_base, **fixed_tables}

    checks = [
        {"table": table, "defect": defect, "treatment": treatment,
         "before": count(dirty[table]), "after": count(fixed[table])}
        for table, defect, treatment, count in CHECKS
    ]
    original, damaged, cleaned = _kpis(base, tables), _kpis(dirty["base"], dirty_tables), _kpis(fixed_base, fixed_tables)
    kpis = [
        {"kpi": name, "original": original[name], "damaged": damaged[name], "cleaned": cleaned[name]}
        for name in original
    ]
    remaining = sum(check["after"] for check in checks)
    LOGGER.info(
        "Cleaning check: %s planted defects, %s left after cleaning",
        f"{sum(check['before'] for check in checks):,}", remaining,
    )
    return {"checks": checks, "kpis": kpis, "remaining": remaining}


def verification_markdown(result: dict[str, Any]) -> list[str]:
    """Markdown section appended to ``reports/cleaning_log.md``."""
    lines = [
        "",
        "## Cleaning check on deliberately damaged data",
        "",
        "The source data needed almost no repair, so the log above cannot prove that the rules work. "
        "`src/cleaning_check.py` therefore plants known defects in a **copy** of the data (about 1% of rows per "
        "defect, fixed seed) and runs the same cleaning code on it. These defects are artificial; they are not "
        "present in the Kaggle file and never reach the modelling data.",
        "",
        "| Table | Planted defect | Before | After | Treatment |",
        "|---|---|---:|---:|---|",
    ]
    lines += [
        f"| {c['table']} | {c['defect']} | {c['before']:,} | {c['after']:,} | {c['treatment']} |"
        for c in result["checks"]
    ]
    lines += [
        "",
        "Effect on key figures. Values that were destroyed cannot be recovered exactly, so small differences from "
        "the original remain.",
        "",
        "| Figure | Original | Damaged | After cleaning |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {k['kpi']} | {k['original']:,.2f} | {k['damaged']:,.2f} | {k['cleaned']:,.2f} |" for k in result["kpis"]
    ]
    return lines + [""]
