"""Module 1 — is the simulated behaviour believable?

Two kinds of evidence, written to ``reports/synthetic_data_check.md``:

* consistency rules, which must have zero violations (tables agree with each
  other and with the Kaggle profile);
* typical values next to the range we consider plausible. The ranges are the
  team's judgement, not published benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ID_COL, REPORTS_DIR
from .data_generation import CHANNELS, MIN_SPENDING_INCOME_USD, NO_CHANNEL
from .utils import get_logger

LOGGER = get_logger(__name__)

SYNTHETIC_CHECK_PATH = REPORTS_DIR / "synthetic_data_check.md"
Tables = dict[str, pd.DataFrame]


def consistency_violations(base: pd.DataFrame, tables: Tables) -> dict[str, int]:
    """Number of rows or customers that break each rule."""
    t, e = tables["transactions"], tables["engagement_monthly"]
    c, u = tables["complaints"], tables["channel_usage"].set_index(ID_COL)
    profile = base.set_index(ID_COL)
    both = t.merge(e, on=[ID_COL, "month_index"], how="outer", indicator=True)
    last = t[t["month_index"] == t["month_index"].max()].set_index(ID_COL)["balance_eom"]
    resolved = c["resolved_rate"] * c["complaint_count_6m"]
    has_txn = both["txn_count"] > 0

    # A channel that is the main one in some month must have a positive overall share.
    used = pd.crosstab(t[ID_COL], t["dominant_channel"]).reindex(columns=CHANNELS, fill_value=0)
    shares = u[[f"pct_{name}" for name in CHANNELS]].loc[used.index].to_numpy()

    spans = t.groupby(ID_COL)["month_index"].agg(["min", "max", "size"])
    first_month = t["month_index"].min()
    late = spans.index[spans["min"] > first_month]
    return {
        "Transactions and engagement cover the same customer-months": int((both["_merge"] != "both").sum()),
        "No gaps in a customer's months, and all end in the latest month": int(
            ((spans["max"] - spans["min"] + 1 != spans["size"]) | (spans["max"] != t["month_index"].max())).sum()
        ),
        "Only customers with tenure 0 joined during the window": int((profile.loc[late, "tenure"] > 0).sum()),
        "Latest month-end balance equals the Kaggle balance": int(((last - profile["balance"].loc[last.index]).abs() > 0.01).sum()),
        "Amount is zero exactly when there are no transactions": int(((t["txn_count"] == 0) != (t["txn_amount"] == 0)).sum()),
        "Main channel is 'none' exactly when there are no transactions": int(
            ((t["txn_count"] == 0) != (t["dominant_channel"] == NO_CHANNEL)).sum()
        ),
        "Main monthly channels appear in the overall channel shares": int(((used.to_numpy() > 0) & (shares <= 0)).sum()),
        "Months with app as main channel have at least one log-in": int(
            (has_txn & (both["dominant_channel"] == "mobile") & (both["app_logins"] == 0)).sum()
        ),
        "App minutes are zero exactly when there are no log-ins": int(((e["app_logins"] == 0) != (e["session_minutes"] == 0)).sum()),
        "Resolved complaints are whole numbers": int(((resolved - resolved.round()).abs() > 0.01).sum()),
        "Complaint type and days are empty when there is no complaint": int(
            ((c["complaint_count_6m"] == 0) & ((c["complaint_type"] != "none") | (c["avg_resolution_days"] > 0))).sum()
        ),
    }


def plausibility_table(base: pd.DataFrame, tables: Tables) -> list[dict[str, Any]]:
    """Typical values with the range the team considers believable."""
    t, e, c = tables["transactions"], tables["engagement_monthly"], tables["complaints"]
    u = tables["channel_usage"].set_index(ID_COL)
    profile = base.set_index(ID_COL)
    income = profile["estimated_salary"].clip(lower=MIN_SPENDING_INCOME_USD)
    months = t.groupby(ID_COL).size()
    spend = t.groupby(ID_COL)["txn_amount"].sum() * 12 / months / income
    counts = t.groupby("month_index")["txn_count"].mean()
    active = e[e["app_logins"] > 0]
    branch = u["pct_branch"] + u["pct_atm"]
    old, young = profile.index[profile["age"] >= 60], profile.index[profile["age"] < 30]
    rows = [
        ("Transactions per customer and month (mean)", t["txn_count"].mean(), 10, 50),
        ("Yearly spending / income (median)", spend.median(), 0.3, 0.9),
        ("Yearly spending / income (95th percentile)", spend.quantile(0.95), 0.5, 1.5),
        ("Change in activity, first to last month (%)", (counts.iloc[-1] / counts.iloc[0] - 1) * 100, -15, 15),
        ("Customer-months without transactions (%)", (t["txn_count"] == 0).mean() * 100, 0, 10),
        ("App log-ins per customer and month (mean)", e["app_logins"].mean(), 5, 30),
        ("Minutes per log-in (mean)", (active["session_minutes"] / active["app_logins"]).mean(), 1, 6),
        ("Customers with a complaint in 6 months (%)", (c["complaint_count_6m"] > 0).mean() * 100, 5, 25),
        ("Branch and ATM share, age 60+ minus under 30 (points)", (branch.loc[old].mean() - branch.loc[young].mean()) * 100, 10, 60),
    ]
    return [{"measure": m, "value": float(v), "low": low, "high": high, "ok": bool(low <= v <= high)} for m, v, low, high in rows]


def run_synthetic_check(base: pd.DataFrame, tables: Tables, path: Path = SYNTHETIC_CHECK_PATH) -> dict[str, Any]:
    violations = consistency_violations(base, tables)
    plausible = plausibility_table(base, tables)
    broken = {rule: count for rule, count in violations.items() if count}
    if broken:
        raise ValueError(f"Simulated tables contradict each other: {broken}")

    lines = [
        "# Simulated Data Check", "",
        "> The four behaviour tables are simulated from the Kaggle profile plus random noise. The churn label is not used. "
        "These checks show that the tables are consistent and believable, not that they describe real customers.", "",
        "## Consistency", "", "| Rule | Violations |", "|---|---:|",
        *[f"| {rule} | {count:,} |" for rule, count in violations.items()], "",
        "## Plausible values", "",
        "The ranges are the team's judgement, not published benchmarks.", "",
        "| Measure | Value | Expected range | Inside |", "|---|---:|---:|---|",
        *[f"| {r['measure']} | {r['value']:.2f} | {r['low']} to {r['high']} | {'yes' if r['ok'] else '**no**'} |" for r in plausible], "",
        "## Main assumptions", "",
        "- The Kaggle balance is the latest month. Earlier months are reconstructed from it; customers with a zero balance keep zero at "
        "month end, as if money only passed through the account.",
        f"- Kaggle salaries go down to a few dollars. Spending uses an income of at least USD {MIN_SPENDING_INCOME_USD:,}.",
        "- Customers with tenure 0 joined during the window, so they have 7 to 11 months of history instead of 12.",
        "- Channel shares are counted from the same transactions as the monthly table. Half of the transactions made in the app are assumed "
        "to need their own log-in.",
        "- Weights that link the profile to behaviour are assumptions chosen by the team. They can be read in `_latent_scores` and the "
        "`_generate_*` functions in `src/data_generation.py`.", "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Simulated data check: 0 contradictions, %s of %s measures plausible", sum(r["ok"] for r in plausible), len(plausible))
    return {"violations": violations, "plausibility": plausible}
