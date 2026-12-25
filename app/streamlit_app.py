"""Module 6 — look-up tool for bank staff, plus the monitoring dashboard.

``streamlit run app/streamlit_app.py`` works on its own: it loads the model in
the same process. Set ``API_URL`` to use the deployed API instead.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PSI_ALERT, PSI_WARNING  # noqa: E402
from src.plotting import ACCENT, MUTED, PRIMARY, STATUS  # noqa: E402
from src.segmentation import SEGMENT_COLORS, SEGMENT_FEATURES  # noqa: E402
from src.serving import FEATURE_LABELS, ChurnService  # noqa: E402

COUNTRIES = ["France", "Germany", "Spain"]
RISK_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
DECISION_ICON = {"ok": "🟢", "warning": "🟡", "investigate": "🟠", "retrain": "🔴", "insufficient": "⚪"}

st.set_page_config(page_title="Retention desk", page_icon="🏦", layout="wide")


class ApiClient:
    """Same methods as ChurnService, answered by the deployed API."""

    def __init__(self, url: str):
        self.http = httpx.Client(base_url=url.rstrip("/"), timeout=60)  # free hosts need time to wake up

    def _get(self, path: str, **params: Any) -> Any:
        response = self.http.get(path, params={k: v for k, v in params.items() if v is not None})
        response.raise_for_status()
        return response.json()

    def predict(self, profile: dict[str, Any], behaviour: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self.http.post("/predict", json={**profile, "behaviour": behaviour})
        response.raise_for_status()
        return response.json()

    def customer(self, customer_id: int) -> dict[str, Any] | None:
        response = self.http.get(f"/customers/{customer_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def call_list(self, limit: int = 50, segment: str | None = None, country: str | None = None) -> list[dict[str, Any]]:
        return self._get("/customers", limit=limit, segment=segment, country=country)

    def segments(self) -> list[dict[str, Any]]:
        return self._get("/segments")

    def monitoring(self) -> dict[str, Any]:
        return self._get("/monitoring")

    def model_info(self) -> dict[str, Any]:
        return self._get("/model")


@st.cache_resource
def backend() -> ChurnService | ApiClient:
    url = os.environ.get("API_URL")
    return ApiClient(url) if url else ChurnService()


def show_decision(result: dict[str, Any]) -> None:
    risk, value, segment = st.columns([4, 5, 9])
    risk_text = ">99%" if result["churn_probability"] > 0.99 else f"{result['churn_probability']:.0%}"
    risk.metric(f"Churn risk: {RISK_ICON[result['risk_band']]} {result['risk_band']}", risk_text)
    value.metric("Expected value of a contact", f"${result['expected_value']:,.0f}")
    segment.metric("Segment", result["segment"] or "Needs behaviour data")
    message = f"**{'Contact' if result['contact'] else 'Do not contact'}.** {result['recommended_action']}."
    if result["channel"]:
        message += f" Channel: {result['channel']}."
    (st.warning if result["contact"] else st.success)(message)
    if result["drivers"]:
        st.markdown("**What moves this score most**")
        for driver in result["drivers"]:
            value_text = driver["value"]
            if driver["feature"] in ("is_active_member", "has_cr_card"):
                value_text = "yes" if value_text else "no"
            elif isinstance(value_text, (int, float)):
                value_text = f"{value_text:,.0f}"
            arrow = "▲" if driver["contribution"] > 0 else "▼"
            st.markdown(f"{arrow} {driver['label']}: {value_text} ({driver['effect']})")
        st.caption("Drivers explain the score. They do not show what would change the customer's mind.")


def lookup_page() -> None:
    st.title("Customer look-up")
    options = [row["customer_id"] for row in backend().call_list(limit=200)]
    left, right = st.columns([2, 1])
    typed = left.text_input("Customer ID", value=str(options[0]) if options else "")
    picked = right.selectbox("or pick from the call list", ["—", *options])
    chosen = str(picked) if picked != "—" else typed.strip()
    if not chosen.isdigit():
        st.info("Enter a numeric customer ID.")
        return
    record = backend().customer(int(chosen))
    if record is None:
        st.error(f"No customer with ID {chosen}.")
        return
    st.subheader(f"Customer {record['customer_id']}")
    show_decision(record)
    profile, behaviour = st.columns(2)
    labels = {**FEATURE_LABELS, "balance": "Balance (USD)", "estimated_salary": "Estimated salary (USD)"}
    yes_no = {"has_cr_card", "is_active_member"}
    rows = [(label, ("Yes" if record[k] else "No") if k in yes_no else f"{record[k]:,.0f}" if isinstance(record[k], (int, float)) else record[k])
            for k, label in labels.items()]
    profile.markdown("**Profile**")
    profile.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True, width="stretch")
    rows = [(label, f"{record[k]:.0%}" if k == "digital_share" else f"{record[k]:,.0f}") for k, label in SEGMENT_FEATURES.items()]
    behaviour.markdown("**Behaviour (simulated)**")
    behaviour.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True, width="stretch")


def score_page() -> None:
    st.title("Score a new customer")
    with st.form("profile"):
        a, b, c = st.columns(3)
        profile = {
            "geography": a.selectbox("Country", COUNTRIES, index=1),
            "gender": a.selectbox("Gender", ["Female", "Male"]),
            "age": a.number_input("Age", 18, 100, 48),
            "credit_score": a.number_input("Credit score", 300, 900, 610),
            "tenure": b.number_input("Years with the bank", 0, 10, 3),
            "num_of_products": b.number_input("Number of products", 1, 4, 1),
            "balance": b.number_input("Balance (USD)", 0.0, 260_000.0, 120_000.0, step=1_000.0),
            "estimated_salary": b.number_input("Estimated salary (USD)", 0.0, 200_000.0, 85_000.0, step=1_000.0),
            "is_active_member": int(c.toggle("Active member", False)),
            "has_cr_card": int(c.toggle("Has a credit card", True)),
        }
        with_behaviour = c.toggle("Add behaviour (assigns a segment)", True)
        st.markdown("**Behaviour, last 12 months**")
        d = st.columns(5)
        behaviour = {
            "frequency_total": d[0].number_input("Transactions", 0, 1_000, 120),
            "monetary_total": d[1].number_input("Value (USD)", 0, 500_000, 16_000, step=1_000),
            "app_logins_total": d[2].number_input("App logins", 0, 1_000, 70),
            "complaint_count_6m": d[3].number_input("Complaints (6 months)", 0, 20, 3),
            "digital_share": d[4].slider("Digital share", 0.0, 1.0, 0.45),
        }
        submitted = st.form_submit_button("Score", type="primary")
    if submitted:
        show_decision(backend().predict(profile, behaviour if with_behaviour else None))


def call_list_page() -> None:
    st.title("Call list")
    st.caption("Customers whose expected contact value is positive, best first. The Kaggle data is historical, so some have already left.")
    a, b, c = st.columns(3)
    capacity = a.number_input("Contacts available", 10, 1_000, 100, step=10)
    segment = b.selectbox("Segment", ["All", *(row["segment"] for row in backend().segments())])
    country = c.selectbox("Country", ["All", *COUNTRIES])
    rows = backend().call_list(int(capacity), None if segment == "All" else segment, None if country == "All" else country)
    if not rows:
        st.info("No customer above the break-even score with these filters.")
        return
    table = pd.DataFrame(rows)
    x, y, z = st.columns(3)
    x.metric("Customers", f"{len(table):,}")
    y.metric("Expected churners", f"{table['churn_probability'].sum():,.0f}")
    z.metric("Expected net value", f"${table['expected_value'].sum():,.0f}")
    table["churn_probability"] *= 100
    table["is_active_member"] = table["is_active_member"].astype(bool)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "customer_id": st.column_config.NumberColumn("Customer", format="%d"), "geography": "Country", "age": "Age",
        "num_of_products": "Products", "is_active_member": "Active", "segment": "Segment", "risk_band": "Risk",
        "balance": st.column_config.NumberColumn("Balance", format="$%,.0f"),
        "churn_probability": st.column_config.ProgressColumn("Churn risk", format="%.0f%%", min_value=0, max_value=100, color=PRIMARY),
        "expected_value": st.column_config.NumberColumn("Expected value", format="$%,.0f"),
    })
    st.download_button("Download CSV", table.to_csv(index=False), "call_list.csv", "text/csv")


def segments_page() -> None:
    st.title("Customer segments")
    st.info("Segments are built on simulated behaviour. Refit them on real transactions before using them.")
    table = pd.DataFrame(backend().segments())
    table["churn_pct"] = table["churn_rate"] * 100
    bars = alt.Chart(table).mark_bar(size=22, cornerRadiusEnd=4).encode(
        x=alt.X("churn_pct:Q", title="Churn rate (%)", axis=alt.Axis(tickCount=5)),
        y=alt.Y("segment:N", sort=table["segment"].tolist(), title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color("segment:N", legend=None, scale=alt.Scale(domain=list(SEGMENT_COLORS), range=list(SEGMENT_COLORS.values()))),
        tooltip=[alt.Tooltip("segment", title="Segment"), alt.Tooltip("churn_pct", title="Churn (%)", format=".1f"),
                 alt.Tooltip("customers", title="Customers", format=",")],
    )
    text = bars.mark_text(align="left", dx=5).encode(text=alt.Text("churn_pct:Q", format=".1f"), color=alt.value(MUTED))
    st.altair_chart((bars + text).properties(height=200), width="stretch")
    for row in table.to_dict("records"):
        with st.expander(f"{row['segment']}: {row['customers']:,} customers, {row['share_of_churners']:.0%} of churners"):
            st.markdown(f"{row['description']}.\n\n**Action:** {row['action']}.\n\n**Channel:** {row['channel']} · **Measure:** {row['measure']}")


def monitoring_page() -> None:
    st.title("Model monitoring")
    data = backend().monitoring()
    if not data:
        st.info("No monitoring results yet. Run `python -m src.run_pipeline monitor`.")
        return
    st.info("These months are simulated from held-out customers. The changes in months 3-5 were planted to test the alarms.")
    history = data["history"]
    month = st.selectbox("Month", [row["month"] for row in history], index=len(history) - 1)
    row = next(r for r in history if r["month"] == month)
    now, base = row["performance"], data["baseline"]
    st.subheader(f"{DECISION_ICON[row['decision']]} {data['decisions'][row['decision']]}")
    st.caption(f"Planted change: {row['scenario']}." + (f" Trigger: {'; '.join(row['reasons'])}." if row["reasons"] else ""))
    cards = st.columns(4)
    cards[0].metric("ROC-AUC", f"{now['roc_auc']:.3f}", f"{now['roc_auc'] - base['roc_auc']:+.3f} vs training")
    cards[1].metric("Recall", f"{now['recall']:.0%}", f"{(now['recall'] - base['recall']) * 100:+.0f} points vs training")
    cards[2].metric("Score PSI", f"{row['score_psi']:.3f}")
    cards[3].metric("Churn rate", f"{now['churn_rate']:.1%}", f"{(now['churn_rate'] - base['churn_rate']) * 100:+.1f} points vs training", delta_color="inverse")

    left, right = st.columns(2)
    left.markdown("**Drift by feature (PSI)**")
    drift = pd.DataFrame(row["drift"])
    bars = alt.Chart(drift).mark_bar(size=12, cornerRadiusEnd=3).encode(
        x=alt.X("psi:Q", title="PSI", scale=alt.Scale(domainMin=0, domainMax=max(0.25, float(drift["psi"].max())))),
        y=alt.Y("feature:N", sort=drift["feature"].tolist(), title=None, axis=alt.Axis(labelLimit=180, labelOverlap=False)),
        color=alt.Color("status:N", title="Status", scale=alt.Scale(domain=list(STATUS), range=list(STATUS.values())), legend=alt.Legend(orient="bottom")),
        tooltip=["feature", alt.Tooltip("psi", format=".3f"), alt.Tooltip("ks", format=".3f"), "status"],
    )
    lines = alt.Chart(pd.DataFrame({"psi": [PSI_WARNING, PSI_ALERT]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(x="psi:Q")
    left.altair_chart((bars + lines).properties(height=420), width="stretch")

    right.markdown("**Performance over time**")
    trend = pd.DataFrame([{"month": r["month"], "metric": name, "value": r["performance"][key]}
                          for r in history for key, name in [("roc_auc", "ROC-AUC"), ("recall", "Recall")]])
    chart = alt.Chart(trend).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0.4, 1])),
        color=alt.Color("metric:N", title=None, scale=alt.Scale(domain=["ROC-AUC", "Recall"], range=[PRIMARY, ACCENT]), legend=alt.Legend(orient="bottom")),
        tooltip=["month", "metric", alt.Tooltip("value", format=".3f")],
    )
    right.altair_chart(chart.properties(height=420), width="stretch")
    st.dataframe(pd.DataFrame([{"Month": r["month"], "Planted change": r["scenario"], "Decision": f"{DECISION_ICON[r['decision']]} {r['decision']}",
                                "Score PSI": round(r["score_psi"], 3), "ROC-AUC": round(r["performance"]["roc_auc"], 3),
                                "Recall": round(r["performance"]["recall"], 3)} for r in history]), hide_index=True, width="stretch")


PAGES = [
    st.Page(lookup_page, title="Customer look-up", icon=":material/person_search:", url_path="lookup", default=True),
    st.Page(score_page, title="Score a customer", icon=":material/calculate:", url_path="score"),
    st.Page(call_list_page, title="Call list", icon=":material/call:", url_path="calls"),
    st.Page(segments_page, title="Segments", icon=":material/groups:", url_path="segments"),
    st.Page(monitoring_page, title="Monitoring", icon=":material/monitoring:", url_path="monitoring"),
]
navigation = st.navigation(PAGES)
with st.sidebar:
    st.caption("Course project. Profiles come from a public Kaggle dataset; behaviour is simulated. Scores support a decision by staff; they do not replace it.")
navigation.run()
