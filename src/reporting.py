"""Module 8 — final report (PDF).

Every number is read from ``reports/metrics/*.json``, so the report always
matches the last pipeline run. Edit the wording here, not in the PDF.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import (
    AVG_CLV_USD,
    BREAK_EVEN_PROBABILITY,
    DOCS_DIR,
    FIGURES_DIR,
    FINAL_REPORT_PATH,
    LIVE_API_URL,
    LIVE_APP_URL,
    METRICS_DIR,
    RETENTION_CAMPAIGN_COST_USD,
    RETENTION_SUCCESS_RATE,
    TEAM_MEMBERS,
)
from .modeling import IMBALANCE_NAMES, MODEL_NAMES, SET_NAMES
from .plotting import ACCENT, DEEP, GRID, INK, MUTED, PANEL, PRIMARY, new_figure, save_figure
from .utils import get_logger, load_json

LOGGER = get_logger(__name__)

RESULT_FILES = ["eda", "cleaning", "feature_selection", "classification", "segmentation", "monitoring"]
TITLE = "Customer Churn Prediction & Segmentation for a Digital Bank"
PENDING = "to be added before submission"
WIDTH = A4[0] - 4 * cm


# ---------------------------------------------------------------------------
# Facts shared by the report and the slides
# ---------------------------------------------------------------------------
def load_results() -> dict[str, Any]:
    missing = [name for name in RESULT_FILES if not (METRICS_DIR / f"{name}.json").exists()]
    if missing:
        raise FileNotFoundError(f"Missing results {missing}. Run `python -m src.run_pipeline all` first.")
    return {name: load_json(METRICS_DIR / f"{name}.json") for name in RESULT_FILES}


def group_rate(eda: dict[str, Any], table: str, group: str) -> float:
    return next(row["churn_rate"] for row in eda["segments"][table] if str(row[table]) == group)


def best_setup(classification: dict[str, Any], **filters: str) -> dict[str, Any]:
    """Cross-validated row with the best PR-AUC among those matching the filters."""
    rows = [row for row in classification["cv"] if all(row[key] == value for key, value in filters.items())]
    return max(rows, key=lambda row: row["pr_auc"])


def campaign(classification: dict[str, Any], policy: str) -> dict[str, Any]:
    return next(row for row in classification["campaign"] if row["policy"].startswith(policy))


def success_sensitivity(row: dict[str, Any], rates: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)) -> list[tuple[float, float, float]]:
    """(success rate, break-even score, net value) for a fixed contact list."""
    return [
        (rate, RETENTION_CAMPAIGN_COST_USD / (AVG_CLV_USD * rate),
         row["churners_reached"] * AVG_CLV_USD * rate - row["contacted"] * RETENTION_CAMPAIGN_COST_USD)
        for rate in rates
    ]


def pilot_size(churn_rate: float, reduction: float = RETENTION_SUCCESS_RATE) -> int:
    """Customers per arm to detect the assumed effect (two-sided 5% test, 80% power)."""
    treated = churn_rate * (1 - reduction)
    variance = churn_rate * (1 - churn_rate) + treated * (1 - treated)
    return math.ceil((1.96 + 0.84) ** 2 * variance / (churn_rate - treated) ** 2)


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
STYLES = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=DEEP, spaceAfter=8),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=11, leading=16, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=DEEP, spaceBefore=16, spaceAfter=7),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK, spaceAfter=7),
    "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK, leftIndent=13, bulletIndent=2, spaceAfter=4),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=MUTED, spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white),
}


def _p(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def _bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(item, STYLES["bullet"], bulletText="\u2022") for item in items]


def _table(header: list[str], rows: list[list[Any]], widths: list[float], numeric: tuple[int, ...] = ()) -> KeepTogether:
    """Table with wrapped cells; ``widths`` are shares of the page width."""
    right = {name: ParagraphStyle(f"{name}_r", parent=STYLES[name], alignment=2) for name in ("cell", "head")}

    def cell(value: Any, column: int, style: str) -> Paragraph:
        return Paragraph(str(value), right[style] if column in numeric else STYLES[style])

    data = [[cell(h, i, "head") for i, h in enumerate(header)]]
    data += [[cell(v, i, "cell") for i, v in enumerate(row)] for row in rows]
    table = Table(data, colWidths=[WIDTH * w / sum(widths) for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DEEP),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PANEL)]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, GRID),
    ]))
    return KeepTogether([table])


def _figure(path: Path, caption: str, width: float = 1.0) -> KeepTogether:
    pixels = ImageReader(str(path)).getSize()
    w = WIDTH * width
    return KeepTogether([Image(str(path), width=w, height=w * pixels[1] / pixels[0]), _p(caption, "caption")])


def _footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Digital bank churn: final report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(document.page))
    canvas.restoreState()


def _plot_drivers(eda: dict[str, Any]) -> Path:
    fig, axes = new_figure(8.0, 3.0, ncols=2)
    for ax, table, title in zip(axes, ["num_of_products", "age_group"], ["Number of products", "Age group"]):
        rows = sorted(eda["segments"][table], key=lambda r: str(r[table]).replace("<", "0"))
        values = [r["churn_rate"] * 100 for r in rows]
        bars = ax.bar([str(r[table]) for r in rows], values, width=0.62, color=[ACCENT if v > 40 else PRIMARY for v in values])
        ax.bar_label(bars, fmt="%.0f%%", padding=2, color=INK, fontsize=9)
        ax.axhline(eda["churn_rate"] * 100, color=MUTED, linestyle="--", linewidth=1)
        ax.set(title=title, ylim=(0, 112), yticks=[])
        ax.grid(visible=False)
    axes[0].set_ylabel("Churn rate (dashed: average)")
    return save_figure(fig, "report_drivers.png")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(path: Path = FINAL_REPORT_PATH) -> Path:
    r = load_results()
    eda, cleaning, selection, clf, seg, mon = (r[name] for name in RESULT_FILES)
    test, base, low_high = clf["test"], clf["baseline_test"], clf["test_interval"]
    top10, everyone, above = campaign(clf, "Model, top 10%"), campaign(clf, "Contact everyone"), campaign(clf, "Model, all above")
    worst = seg["segments"][0]
    worst_campaign = next(c for c in seg["campaign"] if c["segment"] == worst["segment"])
    profile_only, with_all = best_setup(clf, feature_set="base"), best_setup(clf, feature_set="all")
    gain = seg["segment_as_feature"]
    k_row = next(row for row in seg["k_table"] if row["k"] == seg["k"])
    n_top, n_above = pilot_size(top10["precision"]), pilot_size(above["precision"])

    story: list[Any] = [
        _p(escape(TITLE), "title"),
        _p(f"Business Analytics group project &nbsp;|&nbsp; Team: {', '.join(TEAM_MEMBERS) or PENDING}<br/>"
           f"Staff app: {LIVE_APP_URL or PENDING} &nbsp;|&nbsp; API: {LIVE_API_URL or PENDING}", "subtitle"),
        _p("1. Summary", "h1"),
        _p(f"<b>Which customers are likely to leave, and how should the bank respond?</b> Ranking customers with our churn model and "
           f"contacting the top 10% reaches {top10['recall']:.0%} of all churners. {top10['precision']:.0%} of the people on that list "
           f"really leave, {test['lift_10']:.1f} times the average rate. The customer's behavioural segment then tells staff what to say."),
        *_bullets([
            f"<b>Risk is concentrated.</b> Customers with one product who are inactive are 25% of the base and "
            f"{next(c['share_of_churners'] for c in eda['combinations'] if c['products'] == 1 and c['active'] == 0):.0%} of churners. "
            "Age and number of products matter most; tenure and credit score hardly matter.",
            f"<b>The model is worth using.</b> On 2,000 customers it had never seen, {clf['champion']['model_name']} reached ROC-AUC "
            f"{test['roc_auc']:.3f} and PR-AUC {test['pr_auc']:.3f}, against {base['roc_auc']:.3f} and {base['pr_auc']:.3f} for logistic regression.",
            f"<b>It pays, if our cost assumptions hold.</b> Contacting the top 10% is worth USD {top10['net_value']:,.0f} on the test customers; "
            f"contacting everyone is worth USD {everyone['net_value']:,.0f}.",
            f"<b>Start with {escape(worst['segment'])}.</b> They churn at {worst['churn_rate']:.0%} and give the largest campaign value "
            f"(USD {worst_campaign['net_value']:,.0f} on the test customers).",
        ]),
        _p("<b>Recommendation:</b> run a pilot with a randomly chosen control group before a full launch. The lifetime value, campaign cost and "
           "success rate are assumptions, and the behavioural data is simulated. Only a pilot can show that contacting people changes what they do."),

        _p("2. Business problem", "h1"),
        _p(f"Switching banks is easy, and {eda['churn_rate']:.1%} of customers in our data left. A retention contact costs money whether or not the "
           "customer was going to leave, so the question is who to contact, not only who will churn."),
        _table(["Measure", "Value", "Source"], [
            ["Churn rate", f"{eda['churn_rate']:.2%}", "Kaggle data"],
            ["Lifetime value of a kept customer", f"USD {AVG_CLV_USD:,.0f}", "Assumption"],
            ["Cost of one contact", f"USD {RETENTION_CAMPAIGN_COST_USD:,.0f}", "Assumption"],
            ["Share of contacted churners who stay", f"{RETENTION_SUCCESS_RATE:.0%}", "Assumption"],
            ["Break-even churn probability", f"{BREAK_EVEN_PROBABILITY:.2%}", "45 / (1,200 x 20%)"],
        ], [4, 2, 3], numeric=(1,)),
        Spacer(1, 6),
        _p(f"The expected value of a contact is <b>P(churn) x 1,200 x 20% - 45</b>. It is positive only above a churn probability of "
           f"{BREAK_EVEN_PROBABILITY:.2%}, and that is the threshold used everywhere in this project instead of the usual 50%."),

        _p("3. Data", "h1"),
        _p("<b>Real base.</b> The Kaggle file <i>Bank Customer Churn Prediction</i> (gauravtopre) has 10,000 customers in France, Germany and Spain "
           "with ten profile fields and a churn label. It has no missing values and no duplicates."),
        _p("<b>Simulated extension.</b> The brief asks for behavioural data, which Kaggle does not provide. We generate four tables: monthly transactions, "
           "monthly app engagement, complaints and channel use, covering 12 months. Each customer first receives hidden scores (engagement, financial stress, "
           "service friction, digital affinity) computed from the profile plus random noise; behaviour is then drawn from those scores. The tables "
           "describe the same events: channel shares are counted from the transactions, and balances end at the Kaggle balance. Eleven consistency rules are "
           "checked on every run. The churn label is never read. All fields are described in <font face='Courier'>reports/data_dictionary.xlsx</font>."),
        _p("<b>What this means for the results.</b> Simulated behaviour can only repeat what the profile already says, plus noise. It is useful for building and "
           "testing the full system, but it is not evidence about real customers. We mark it as simulated wherever it appears."),

        _p("4. What the data shows", "h1"),
        _figure(_plot_drivers(eda), "Figure 1. Churn by number of products and by age. Kaggle data, 10,000 customers; three or four products: 326 customers."),
        *_bullets([
            f"<b>Products:</b> two products is the safe point ({group_rate(eda, 'num_of_products', '2'):.1%}). One product means "
            f"{group_rate(eda, 'num_of_products', '1'):.1%}; three or four means more than 80%, possibly a sign of mis-selling.",
            f"<b>Age:</b> churn climbs to {group_rate(eda, 'age_group', '50-59'):.0%} at ages 50-59, then falls. A straight-line model misses this shape.",
            f"<b>Country:</b> Germany churns at {group_rate(eda, 'geography', 'Germany'):.1%}, twice the rate of France "
            f"({group_rate(eda, 'geography', 'France'):.1%}), and the gap remains among customers with a positive balance.",
            f"<b>Activity:</b> inactive members churn at {group_rate(eda, 'is_active_member', '0'):.1%}, active ones at {group_rate(eda, 'is_active_member', '1'):.1%}.",
        ]),
        _p("Strength of the link with churn, by Cramer's V: "
           + ", ".join(f"{a['feature'].lower()} {a['cramers_v']:.2f}" for a in eda["association"] if a["source"] == "Kaggle")
           + ". With 10,000 customers even small gaps are statistically significant, so we rank by strength and not by p-value."),

        _p("5. Data cleaning", "h1"),
        _p("Rules: remove duplicate and orphan rows, unify categories, set impossible values to missing and fill them with the median, and flag statistical "
           "outliers without deleting them, because a large balance is often a valuable customer. The cleaned tables must pass a strict validation."),
        _p(f"The source files were already clean, which does not prove that the rules work. We therefore damaged a <b>copy</b> of the data on purpose and ran the "
           f"same code on it: {sum(c['before'] for c in cleaning['verification']['checks']):,} planted defects, "
           f"{cleaning['verification']['remaining']} left after cleaning. This is a test of the code; the errors are not from the Kaggle file."),
        _table(["Key figure", "Original", "Damaged copy", "After cleaning"],
               [[k["kpi"], f"{k['original']:,.2f}", f"{k['damaged']:,.2f}", f"{k['cleaned']:,.2f}"] for k in cleaning["verification"]["kpis"]],
               [4, 2, 2, 2], numeric=(1, 2, 3)),

        _p("6. Features", "h1"),
        _p(f"We built {selection['candidates']} candidate features: the profile, account ratios, recency/frequency/monetary measures, three-month trends, "
           f"engagement, complaints and channel mix. Selection on the training customers kept {len(selection['selected'])}: drop constant columns, keep one of "
           "each highly correlated pair, then keep only features whose shuffling hurts predictions on held-out folds."),
        _p("Splitting comes first (80% training, 20% test). Imputing, encoding, scaling and SMOTE sit inside the model pipeline, so they learn from training folds only."),

        _p("7. Churn model", "h1"),
        _p("We compared three algorithms, three feature sets and three ways to handle the imbalance (27 setups) with five-fold cross-validation. The main measure "
           "is PR-AUC, which focuses on finding the minority who leave. The table shows the best setup of each algorithm."),
        _table(["Model", "Features", "Imbalance", "PR-AUC", "ROC-AUC", "Lift, top 10%"],
               [[MODEL_NAMES[b["model"]], SET_NAMES[b["feature_set"]], IMBALANCE_NAMES[b["imbalance"]], f"{b['pr_auc']:.3f}", f"{b['roc_auc']:.3f}", f"{b['lift_10']:.2f}"]
                for b in (best_setup(clf, model=m) for m in ("xgboost", "random_forest", "logistic", "dummy"))],
               [3, 2.4, 2, 1.4, 1.4, 1.8], numeric=(3, 4, 5)),
        Spacer(1, 6),
        *_bullets([
            f"<b>Simulated behaviour did not help.</b> The profile alone gives PR-AUC {profile_only['pr_auc']:.3f}; all features give {with_all['pr_auc']:.3f}. "
            "We therefore serve the simpler model. Real transaction data could change this, and the comparison is ready to be repeated.",
            "<b>SMOTE and class weights did not help either.</b> They do not improve the ranking and they distort the probabilities, which the value formula needs. "
            "The business threshold handles the imbalance.",
        ]),
        _p("Result on the test customers (scored once)", "h2"),
        _table(["Measure", clf["champion"]["model_name"], "95% interval", "Logistic baseline"],
               [[label, f"{test[key]:.3f}", f"{low_high[key][0]:.3f} to {low_high[key][1]:.3f}", f"{base[key]:.3f}"]
                for key, label in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision", "Precision at 18.75%"), ("recall", "Recall at 18.75%"),
                                   ("f1", "F1 at 18.75%"), ("lift_10", "Lift, top 10%")]],
               [3, 2, 2.4, 2], numeric=(1, 2, 3)),
        Spacer(1, 8),
        _figure(FIGURES_DIR / "model_gains.png", "Figure 2. Share of churners reached when customers are contacted in order of score. Test customers.", 0.72),
        _table(["Policy (2,000 test customers)", "Contacted", "Churners reached", "Precision", "Net value, USD"],
               [[c["policy"], f"{c['contacted']:,}", f"{c['churners_reached']:,}", f"{c['precision']:.0%}", f"{c['net_value']:,.0f}"] for c in clf["campaign"]],
               [4, 1.6, 2, 1.5, 2], numeric=(1, 2, 3, 4)),
        Spacer(1, 6),
        _p(
           "<b>How much depends on the 20% success rate?</b> For the same top-10% list: "
           + "; ".join(f"{rate:.0%} success gives USD {value:,.0f}" for rate, _, value in success_sensitivity(top10))
           + ". The success rate moves the result more than any modelling choice, which is why the pilot matters."),
        _p("One caution: a first quick comparison of two algorithms, before the selection rule was written, used all 10,000 rows. All reported choices were made on the "
           "training customers only."),
        _p("Fairness", "h2"),
        _p(f"The model uses gender, country and age. Removing gender costs almost nothing (PR-AUC {clf['sensitive_ablation'][1]['pr_auc']:.3f} against "
           f"{clf['sensitive_ablation'][0]['pr_auc']:.3f}); removing age costs a lot ({clf['sensitive_ablation'][4]['pr_auc']:.3f}). Recall also differs: "
           + ", ".join(f"{g['group']} {g['recall']:.0%}" for g in clf["subgroups"] if g["dimension"] == "Age")
           + ". We recommend dropping gender before real use and having compliance review age and country."),

        _p("8. Customer segments", "h1"),
        _p(f"K-Means groups customers by transactions, value, app logins, complaints and digital share. We chose k = {seg['k']} with a fixed rule on stability, "
           f"size and separation. The groups are stable (agreement {k_row['stability']:.2f} when refitted on samples) but overlap (silhouette "
           f"{k_row['silhouette']:.2f}). Hierarchical clustering draws the borders differently (agreement {seg['ward']['agreement']:.2f}). Read them as "
           "practical groups for choosing an action, not as natural types. They rest on simulated behaviour."),
        _figure(FIGURES_DIR / "segment_churn.png", "Figure 3. Churn rate by segment, all customers.", 0.85),
        _table(["Segment", "Transactions", "Value, USD", "Logins", "Complaints", "Digital share", "Median age", "Active"],
               [[f"<b>{escape(s['segment'])}</b>", f"{s['frequency_total']:,.0f}", f"{s['monetary_total']:,.0f}", f"{s['app_logins_total']:,.0f}",
                 f"{s['complaint_count_6m']:.1f}", f"{s['digital_share']:.0%}", f"{s['age']:.0f}", f"{s['active_share']:.0%}"] for s in seg["segments"]],
               [3.1, 1.9, 1.4, 1.4, 1.8, 1.3, 1.3, 1.2], numeric=(1, 2, 3, 4, 5, 6, 7)),
        Spacer(1, 6),
        _p(f"<b>Do segments improve the prediction?</b> No: PR-AUC changes by {gain['gain']:+.4f} (standard error {gain['gain_se']:.4f}). The two models do "
           "different jobs. The score decides who to contact, the segment decides how."),

        _p("9. Retention strategy", "h1"),
        _table(["Segment", "Action for customers above 18.75%", "Channel", "Test customers to contact", "Net value, USD", "Success measure"],
               [[f"<b>{escape(s['segment'])}</b>", s["action"], s["channel"], f"{c['contacted']} of {c['customers']}", f"{c['net_value']:,.0f}", s["measure"]]
                for s in seg["segments"] for c in seg["campaign"] if c["segment"] == s["segment"]],
               [2.5, 4.2, 1.8, 1.8, 1.4, 2.7], numeric=(4,)),
        Spacer(1, 6),
        _p("In every segment, contacting only customers above the threshold is worth more than contacting the whole segment. " + _blanket_sentence(seg)),
        _p("Pilot design", "h2"),
        *_bullets([
            "Take the top 10% by score, then assign customers at random to an offer group and a control group that receives nothing.",
            f"To detect the assumed 20% reduction in churn with 80% power, use at least <b>{n_top} customers per group</b> from the top 10%, or "
            f"{n_above} per group from all customers above break-even.",
            "Measure churn after one quarter, complaints, and cost per kept customer. Continue only if the interval for net value is above zero.",
        ]),

        _p("10. Deployment", "h1"),
        _p("The API (FastAPI) scores a profile, looks up a customer, returns the call list and reports model and monitoring status. The staff app (Streamlit) has five "
           "pages: look-up, scoring a new customer, call list, segments and monitoring. Both use the same scoring code as training, and a test checks that they return "
           "the same numbers. Inputs outside valid ranges are rejected, and the service refuses a model file that differs from the one we built."),
        _figure(DOCS_DIR / "screenshots" / "lookup.png", "Figure 4. Customer look-up in the staff app.", 0.85),

        _p("11. Monitoring", "h1"),
        _p("Each batch of new customers is compared with the training customers. PSI measures how far a distribution has moved: below 0.10 is normal, 0.20 or more is a "
           "clear shift. When churn labels arrive, about a quarter later, ROC-AUC and recall are checked as well."),
        _table(["Decision", "Trigger"], [
            ["Watch", "Any PSI of 0.10 or more"],
            ["Investigate", "Score PSI of 0.20 or more, or 25% of features at 0.20 or more"],
            ["Retrain", "ROC-AUC down by more than 0.05, or recall down by more than 0.10"],
        ], [1.4, 5]),
        Spacer(1, 6),
        _p("There is no live traffic, so we <b>simulated</b> six months from the test customers and planted changes in months 3 to 5 to test the alarms."),
        _table(["Month", "Planted change", "Score PSI", "ROC-AUC", "Recall", "Decision"],
               [[h["month"], h["scenario"], f"{h['score_psi']:.2f}", f"{h['performance']['roc_auc']:.3f}", f"{h['performance']['recall']:.3f}", h["decision"].replace("ok", "no action").replace("warning", "watch").capitalize()]
                for h in mon["history"]], [1.3, 5, 1.3, 1.3, 1.2, 1.7], numeric=(2, 3, 4)),
        Spacer(1, 6),
        _p("Month 5 is the important case. A rival offer changes who leaves but not what customers look like, so PSI stays low and only labelled results reveal the "
           "problem. " + _alarm_sentence(mon)),

        _p("12. Limitations", "h1"),
        *_bullets([
            "<b>No dates.</b> The Kaggle label does not say when a customer left. \"Next quarter\" is our reading, so scores rank similarity to past churners; they are not verified forecasts.",
            "<b>Simulated behaviour.</b> Segments, trends and complaint patterns come from our generator. They must be rebuilt on real data.",
            "<b>Prediction is not effect.</b> The model finds people likely to leave, not people who will stay because we call.",
            "<b>One value for everyone.</b> All customers have the same assumed lifetime value and contact cost, although a personal call costs more than an app message.",
            "<b>One snapshot, three countries.</b> Results may not hold for another bank or period.",
            "<b>Demo-level service.</b> The API has no login and must not receive real customer data as it is.",
        ]),
        _p("Next steps", "h2"),
        *_bullets([
            "Run the pilot, then replace the assumed success rate with the measured one and model the effect of contact directly (uplift).",
            "Collect dated churn events and real transactions; test on a later period than the training data.",
            "Estimate lifetime value per customer and cost per channel.",
            "Add access control and logging before any internal use.",
        ]),

        _p("Appendix: reproduce the results", "h1"),
        _p("<font face='Courier'>pip install -r requirements.txt</font><br/><font face='Courier'>python -m src.run_pipeline all</font><br/>"
           "The seed is fixed (42). Detailed tables are in <font face='Courier'>reports/</font>: "
           "eda_insights, cleaning_log, feature_selection, model_report, segmentation_report and monitoring_report. "
           "Design decisions are in <font face='Courier'>docs/decisions.md</font>."),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                                 title=TITLE, author=", ".join(TEAM_MEMBERS) or "Business Analytics project team")
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    LOGGER.info("Wrote final report -> %s (%s pages)", path.name, document.page)
    return path


def _blanket_sentence(segmentation: dict[str, Any]) -> str:
    losing = [c for c in segmentation["campaign"] if c["net_value_all"] < 0]
    if not losing:
        return ""
    worst = min(losing, key=lambda c: c["net_value_all"])
    return f"Contacting all {worst['segment']} would lose USD {-worst['net_value_all']:,.0f} on the test customers."


def _alarm_sentence(monitoring: dict[str, Any]) -> str:
    """One sentence on how reliable the alarms are across repeated batches."""
    rates = {row["scenario"]: row for row in monitoring["alarm_rates"]}
    small, medium = rates["Rival offer, 4% accept"], rates["Rival offer, 8% accept"]
    return (f"Repeating each scenario 100 times, unchanged months gave a false retraining alarm in {rates['No change']['retrain']:.0%} of cases. "
            f"If only 4% of two-product customers accept the rival offer, the alarm rings in {small['retrain']:.0%} of batches; at 8% it rings in {medium['retrain']:.0%}.")
