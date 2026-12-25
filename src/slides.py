"""Module 8 — presentation (PPTX) with native, editable charts and speaker notes.

Numbers come from ``reports/metrics/*.json``, like the report.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_THEME_COLOR as THEME
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from .config import (
    AVG_CLV_USD,
    BREAK_EVEN_PROBABILITY,
    DOCS_DIR,
    LIVE_APP_URL,
    RETENTION_CAMPAIGN_COST_USD,
    RETENTION_SUCCESS_RATE,
    SLIDES_PATH,
    TEAM_MEMBERS,
)
from .plotting import ACCENT, CATEGORICAL, DEEP, INK, MUTED, PANEL
from .reporting import PENDING, best_setup, campaign, group_rate, load_results, pilot_size, success_sensitivity
from .segmentation import SEGMENT_COLORS
from .utils import get_logger

LOGGER = get_logger(__name__)

# Theme slots, so the whole deck can be recoloured in PowerPoint (Design > Variants > Colors).
THEME_COLORS = {"dk1": INK, "lt1": "#FFFFFF", "dk2": DEEP, "lt2": PANEL, **{f"accent{i}": c for i, c in enumerate(CATEGORICAL, 1)}, "accent6": MUTED}
TEXT, WHITE, DARK, LIGHT = THEME.TEXT_1, THEME.BACKGROUND_1, THEME.TEXT_2, THEME.BACKGROUND_2
MAIN, HOT, GREY = THEME.ACCENT_1, THEME.ACCENT_2, THEME.ACCENT_6
SEGMENT_THEME = {name: getattr(THEME, f"ACCENT_{CATEGORICAL.index(color) + 1}") for name, color in SEGMENT_COLORS.items()}
LEFT, FULL = 0.6, 12.13


class Deck:
    """Thin wrapper around python-pptx: one title position, one text style, one chart style."""

    def __init__(self) -> None:
        self.file = Presentation()
        self.file.slide_width, self.file.slide_height = Inches(13.333), Inches(7.5)
        master = self.file.slide_master
        part = next(rel.target_part for rel in master.part.rels.values() if rel.reltype.endswith("/theme"))
        xml = part.blob.decode("utf-8")
        for slot, color in THEME_COLORS.items():
            xml = re.sub(rf"<a:{slot}>.*?</a:{slot}>", f'<a:{slot}><a:srgbClr val="{color[1:]}"/></a:{slot}>', xml, flags=re.S)
        xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', r"\1Calibri", xml)
        part._blob = xml.encode("utf-8")
        self.layout = self.file.slide_layouts.get_by_name("Title Only")
        for layout in list(self.file.slide_layouts):
            if layout is not self.layout:
                self.file.slide_layouts.remove(layout)
        for holder in [*master.placeholders, *self.layout.placeholders]:
            if holder.placeholder_format.type is not None and holder.placeholder_format.idx == 0:
                self._place(holder, LEFT, 0.42, FULL, 1.05)
                holder.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                holder.text_frame.word_wrap = True
                holder.text_frame.margin_left = 0
                paragraph = holder.text_frame.paragraphs[0]
                paragraph.alignment = PP_ALIGN.LEFT
        style = master._element.find(".//{*}titleStyle/{*}lvl1pPr")
        style.set("algn", "l")
        run = style.find("{*}defRPr")
        run.set("sz", "3000")
        run.set("b", "1")
        fill = run.find("{*}solidFill/{*}schemeClr")
        fill.set("val", "tx2")
        for holder in [*master.placeholders, *self.layout.placeholders]:
            if holder.placeholder_format.idx != 0:  # unused date, footer and body frames of the 4:3 template
                holder._element.getparent().remove(holder._element)

    @staticmethod
    def _place(shape: Any, x: float, y: float, w: float, h: float) -> None:
        shape.left, shape.top, shape.width, shape.height = (Inches(v) for v in (x, y, w, h))

    def slide(self, title: str, notes: str, dark: bool = False) -> Any:
        slide = self.file.slides.add_slide(self.layout)
        slide.shapes.title.text = title
        slide.notes_slide.notes_text_frame.text = notes
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.theme_color = DARK
            slide.shapes.title.text_frame.paragraphs[0].runs[0].font.color.theme_color = WHITE
        elif len(self.file.slides) > 1:
            self.text(slide, str(len(self.file.slides)), 12.2, 6.98, 0.55, 0.3, size=10, color=GREY, align=PP_ALIGN.RIGHT)
        return slide

    def text(self, slide: Any, content: str | list[Any], x: float, y: float, w: float, h: float, size: float = 16, color: Any = TEXT,
             bold: bool = False, align: Any = PP_ALIGN.LEFT, anchor: Any = MSO_ANCHOR.TOP, gap: float = 6) -> Any:
        """``content`` is a string or a list of paragraphs; ``(bold part, rest)`` tuples mix weights."""
        box = slide.shapes.add_textbox(*(Inches(v) for v in (x, y, w, h)))
        frame = box.text_frame
        frame.word_wrap, frame.vertical_anchor = True, anchor
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for i, item in enumerate(content if isinstance(content, list) else [content]):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.alignment, paragraph.space_after = align, Pt(gap)
            for part, strong in ([(item[0], True), (item[1], False)] if isinstance(item, tuple) else [(item, bold)]):
                run = paragraph.add_run()
                run.text = part
                run.font.size, run.font.bold, run.font.color.theme_color = Pt(size), strong, color
        return box

    def card(self, slide: Any, x: float, y: float, w: float, h: float, color: Any = LIGHT) -> Any:
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *(Inches(v) for v in (x, y, w, h)))
        shape.adjustments[0] = 0.04
        shape.fill.solid()
        shape.fill.fore_color.theme_color = color
        shape.line.fill.background()
        shape.shadow.inherit = False
        return shape

    def stat(self, slide: Any, value: str, label: str, x: float, y: float, w: float, h: float = 2.0, color: Any = MAIN) -> None:
        self.card(slide, x, y, w, h)
        self.text(slide, value, x + 0.25, y + 0.2, w - 0.5, 0.85, size=44, color=color, bold=True)
        self.text(slide, label, x + 0.25, y + 1.1, w - 0.5, h - 1.2, size=15)

    def chart(self, slide: Any, kind: Any, categories: list[str], series: dict[str, list[float]], x: float, y: float, w: float, h: float,
              title: str, number_format: str = "0", colors: list[Any] | None = None, top: float | None = None, bottom: float = 0,
              labels: bool = True, legend: bool = False) -> Any:
        """Native chart. ``colors`` colours the points of a single series."""
        data = CategoryChartData(number_format=number_format)
        data.categories = categories
        for name, values in series.items():
            data.add_series(name, values)
        chart = slide.shapes.add_chart(kind, *(Inches(v) for v in (x, y, w, h)), data).chart
        chart.font.size, chart.font.color.theme_color = Pt(13), TEXT
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        run = chart.chart_title.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.color.theme_color = Pt(14), True, TEXT
        chart.has_legend = legend
        if legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        value_axis, category_axis = chart.value_axis, chart.category_axis
        value_axis.minimum_scale = bottom
        if top is not None:
            value_axis.maximum_scale = top
        value_axis.has_major_gridlines = not labels
        value_axis.visible = not labels
        if not labels:
            value_axis.major_gridlines.format.line.color.theme_color = LIGHT
            value_axis.format.line.fill.background()
        category_axis.format.line.color.theme_color = GREY
        category_axis.has_major_gridlines = False
        line = kind in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE)
        if kind == XL_CHART_TYPE.BAR_CLUSTERED:
            category_axis.reverse_order = True
        plot = chart.plots[0]
        if not line:
            plot.gap_width = 55
        if labels:
            plot.has_data_labels = True
            plot.data_labels.number_format, plot.data_labels.number_format_is_linked = number_format, False
            plot.data_labels.position = XL_LABEL_POSITION.ABOVE if line else XL_LABEL_POSITION.OUTSIDE_END
            plot.data_labels.font.size = Pt(13)
        for i, item in enumerate(plot.series):
            color = [MAIN, HOT, GREY][i % 3]
            if line:
                item.smooth = False
                item.format.line.width, item.format.line.color.theme_color = Pt(2.5), color
                item.marker.format.fill.solid()
                item.marker.format.fill.fore_color.theme_color = color
                item.marker.format.line.color.theme_color = color
                continue
            item.format.fill.solid()
            item.format.fill.fore_color.theme_color = color
            for j, point_color in enumerate(colors or []):
                fill = item.points[j].format.fill
                fill.solid()
                fill.fore_color.theme_color = point_color
        return chart

    def table(self, slide: Any, rows: list[list[str]], widths: list[float], x: float, y: float, w: float, row_height: float = 0.42,
              size: float = 14, numeric: tuple[int, ...] = ()) -> Any:
        shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(w), Inches(row_height * len(rows)))
        table = shape.table
        for column, share in zip(table.columns, widths):
            column.width = Inches(w * share / sum(widths))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.text, cell.vertical_anchor = str(value), MSO_ANCHOR.MIDDLE
                cell.margin_top = cell.margin_bottom = Inches(0.05)
                cell.fill.solid()
                cell.fill.fore_color.theme_color = DARK if i == 0 else LIGHT if i % 2 == 0 else WHITE
                paragraph = cell.text_frame.paragraphs[0]
                paragraph.alignment = PP_ALIGN.RIGHT if j in numeric else PP_ALIGN.LEFT
                font = paragraph.runs[0].font if paragraph.runs else paragraph.font
                font.size, font.bold = Pt(size), i == 0 or j == 0
                font.color.theme_color = WHITE if i == 0 else TEXT
        return table

    def source(self, slide: Any, content: str) -> None:
        self.text(slide, content, LEFT, 6.98, 11, 0.3, size=11, color=GREY)


def build_slides(path: Path = SLIDES_PATH) -> Path:
    r = load_results()
    eda, clf, seg, mon = r["eda"], r["classification"], r["segmentation"], r["monitoring"]
    check, selection = r["cleaning"]["verification"], r["feature_selection"]
    test, base = clf["test"], clf["baseline_test"]
    top10, everyone, above = campaign(clf, "Model, top 10%"), campaign(clf, "Contact everyone"), campaign(clf, "Model, all above")
    combos = {(c["products"], c["active"]): c for c in eda["combinations"]}
    segments = seg["segments"]
    results_by_segment = {c["segment"]: c for c in seg["campaign"]}
    bar, column = XL_CHART_TYPE.BAR_CLUSTERED, XL_CHART_TYPE.COLUMN_CLUSTERED
    deck = Deck()

    # 1 — title
    s = deck.slide("Which customers will leave, and what should the bank do about it?",
                   "Introduce the team. One sentence: we built a system that ranks customers by churn risk and tells staff how to act on it.", dark=True)
    deck._place(s.shapes.title, LEFT, 2.0, 10.5, 1.9)
    s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
    deck.text(s, ["Customer churn prediction and segmentation for a digital bank", f"Team: {', '.join(TEAM_MEMBERS) or PENDING}"],
              LEFT, 4.3, 10.5, 1.0, size=18, color=WHITE)

    # 2 — answer first
    s = deck.slide(f"Contacting the riskiest 10% reaches {top10['recall']:.0%} of churners",
                   f"The answer first. On 2,000 customers the model had never seen, we contact 200 and {top10['churners_reached']} of them really leave. "
                   "The money figures rest on assumed values for lifetime value, cost and success rate. That is why we ask for a pilot, not a launch.")
    deck.stat(s, f"{test['lift_10']:.1f}x", "as many churners on the list as in a random list of the same size", 0.6, 1.8, 3.85)
    deck.stat(s, f"{top10['precision']:.0%}", "of the people on the list really leave (average customer: 20%)", 4.74, 1.8, 3.85)
    deck.stat(s, f"${top10['net_value'] / 1000:,.1f}k", f"net value from 200 contacts, against ${everyone['net_value'] / 1000:,.1f}k for contacting all 2,000", 8.88, 1.8, 3.85, color=HOT)
    deck.text(s, [("What we built: ", f"a churn model, {_count_word(len(segments))} customer segments, an API, a staff app and monitoring."),
                  ("What we recommend: ", f"a pilot on the top 10%, starting with {segments[0]['segment']}."),
                  ("What we do not know yet: ", "whether contacting people changes what they do. Only a pilot can show that.")],
              LEFT, 4.35, 11.8, 2.2, size=20, gap=12)
    deck.source(s, "2,000 test customers. Value assumes $1,200 lifetime value, $45 per contact, 20% success.")

    # 3 — economics
    s = deck.slide(f"A contact pays only when churn risk is above {BREAK_EVEN_PROBABILITY:.2%}",
                   "Walk through the formula once. A sure churner is worth 240 minus 45, so 195 dollars. A random customer is worth about 4 dollars. "
                   "Break-even is 45 divided by 240. This replaces the usual 50 percent threshold.")
    for i, (value, label) in enumerate([("Risk", "chance that the customer leaves"), (f"${AVG_CLV_USD:,.0f}", "lifetime value of a kept customer"),
                                        (f"{RETENTION_SUCCESS_RATE:.0%}", "of contacted churners stay"), (f"${RETENTION_CAMPAIGN_COST_USD:,.0f}", "cost of one contact")]):
        x = 0.6 + i * 3.15
        deck.stat(s, value, label, x, 1.75, 2.68, 1.85, color=HOT if i == 3 else MAIN)
        if i < 3:
            deck.text(s, ["×", "×", "−"][i], x + 2.68, 2.2, 0.47, 0.8, size=30, bold=True, align=PP_ALIGN.CENTER, color=GREY)
    value = AVG_CLV_USD * RETENTION_SUCCESS_RATE
    deck.chart(s, bar, ["Certain churner", "Average customer (20% risk)", "Customer with 10% risk"],
               {"Net value": [value - RETENTION_CAMPAIGN_COST_USD, eda["churn_rate"] * value - RETENTION_CAMPAIGN_COST_USD, 0.1 * value - RETENTION_CAMPAIGN_COST_USD]},
               0.6, 3.95, 12.1, 2.85, "Expected net value of one contact (USD)", '"$"0;"-$"0', [MAIN, GREY, HOT], top=230, bottom=-60)
    s.shapes[-1].chart.category_axis.tick_label_position = _low()
    deck.source(s, "Lifetime value, cost and success rate are project assumptions, not data.")

    # 4 — data
    s = deck.slide("Real customer profiles, extended with simulated behaviour",
                   "Be open about this. Kaggle gives profiles and the churn label. The brief requires behavioural data, so we simulate it from the profile plus noise. "
                   "We never use the churn label to simulate. The consequence: simulated behaviour cannot prove anything about real customers.")
    for x, color, head, big, lines in [
        (0.6, MAIN, "Real: Kaggle", "10,000 customers", ["France, Germany and Spain", "10 profile fields, such as age, products, balance and activity", f"Churn label: {eda['churn_rate']:.1%} left", "No missing values, no duplicates"]),
        (6.82, HOT, "Simulated: our generator", "4 tables, 12 months", ["Transactions, app engagement, complaints, channel use", "Drawn from the profile plus random noise", "The churn label is never used", "Every field is in the data dictionary"]),
    ]:
        deck.card(s, x, 1.75, 5.91, 4.35)
        deck.text(s, head, x + 0.35, 2.0, 5.2, 0.4, size=18, bold=True, color=color)
        deck.text(s, big, x + 0.35, 2.45, 5.2, 0.7, size=32, bold=True)
        deck.text(s, lines, x + 0.35, 3.4, 5.2, 2.6, size=17, gap=9)
    deck.text(s, "Consequence: we use simulated behaviour to build the full system, not as evidence about real customers.", LEFT, 6.35, 12, 0.4, size=17, bold=True)

    # 5 — EDA drivers
    def bars(name: str) -> tuple[list[str], list[float]]:
        rows = sorted(eda["segments"][name], key=lambda row: str(row[name]).replace("<", "0"))
        return [str(row[name]) for row in rows], [row["churn_rate"] for row in rows]

    s = deck.slide("Products and age separate churners best",
                   "Two products is the safe point. Three or four products is a small group of 326 customers but almost all leave; check for mis-selling. "
                   "Age peaks at 50 to 59. These shapes explain why tree models beat logistic regression later.")
    for x, name, title in [(0.6, "num_of_products", "Churn rate by number of products"), (6.82, "age_group", "Churn rate by age group")]:
        labels, values = bars(name)
        deck.chart(s, column, labels, {"Churn rate": values}, x, 1.7, 5.91, 4.3, title, "0%", [HOT if v > 0.4 else MAIN for v in values], top=1.1)
    strength = {a["feature"]: a["cramers_v"] for a in eda["association"]}
    deck.text(s, f"Link with churn (Cramer's V): products {strength['Number of products']:.2f}, age {strength['Age group']:.2f}, country {strength['Country']:.2f}, "
                 f"activity {strength['Active member']:.2f}. Credit score ({strength['Credit score band']:.2f}) and tenure ({strength['Tenure group']:.2f}) hardly matter.",
              LEFT, 6.2, 12, 0.65, size=16)
    deck.source(s, f"Kaggle data, 10,000 customers. Average churn {eda['churn_rate']:.1%}.")

    # 6 — combined risk
    s = deck.slide(f"One product and no activity: 25% of customers, {combos[(1, 0)]['share_of_churners']:.0%} of churners",
                   "Risks combine. This is one simple rule that a branch manager can remember. Germany is the other finding: twice the churn of France, "
                   "and the gap stays when we compare only customers with a positive balance.")
    order = [((1, 0), "1 product, inactive"), ((1, 1), "1 product, active"), ((2, 0), "2 products, inactive"), ((2, 1), "2 products, active")]
    deck.chart(s, bar, [label for _, label in order], {"Churn rate": [combos[key]["churn_rate"] for key, _ in order]}, 0.6, 1.7, 7.4, 4.9,
               "Churn rate by products and activity", "0.0%", [HOT, MAIN, MAIN, MAIN], top=0.45)
    deck.card(s, 8.4, 1.75, 4.33, 4.7)
    deck.text(s, "Country matters too", 8.7, 2.0, 3.8, 0.4, size=18, bold=True)
    deck.text(s, f"{group_rate(eda, 'geography', 'Germany'):.0%}", 8.7, 2.5, 3.8, 0.8, size=44, bold=True, color=HOT)
    deck.text(s, "churn in Germany", 8.7, 3.3, 3.8, 0.4, size=16)
    deck.text(s, f"{group_rate(eda, 'geography', 'France'):.0%}", 8.7, 3.95, 3.8, 0.8, size=44, bold=True, color=MAIN)
    deck.text(s, "churn in France. The gap remains among customers with a positive balance.", 8.7, 4.75, 3.8, 1.2, size=16)
    deck.source(s, "Kaggle data. Customers with three or four products are not shown in the chart.")

    # 7 — cleaning
    s = deck.slide(f"Cleaning rules repaired all {sum(c['before'] for c in check['checks']):,} errors we planted",
                   "The Kaggle file was already clean, so a normal before and after table would show nothing. We damaged a copy on purpose and ran the same code. "
                   "Say clearly: these errors are ours, not Kaggle's. Destroyed values are replaced by medians, so totals are close but not identical.")
    chosen = ["Impossible age", "Negative balance", "Country spelling and case", "Duplicate customer-month", "Missing login count", "Customer not in base", "Shares do not sum to 1"]
    picked = [c for c in check["checks"] if c["defect"] in chosen]
    deck.table(s, [["Planted error (in a copy)", "Treatment", "Before", "After"]] + [[c["defect"], c["treatment"], f"{c['before']:,}", str(c["after"])] for c in picked],
               [3.2, 3, 1.1, 1.0], 0.6, 1.75, 7.6, 0.52, numeric=(2, 3))
    kpi = {k["kpi"]: k for k in check["kpis"]}
    deck.chart(s, column, ["Original", "Damaged", "Cleaned"], {"Mean age": [kpi["Mean age"][k] for k in ("original", "damaged", "cleaned")]},
               8.6, 1.7, 4.1, 3.0, "Mean age", "0.0", [MAIN, HOT, MAIN], top=48)
    deck.text(s, [("Outliers are kept. ", "A large balance is often a valuable customer."), ("Strict check after cleaning. ", "The pipeline stops if any rule is broken.")],
              8.6, 4.9, 4.1, 1.8, size=16, gap=10)
    deck.source(s, f"{len(picked)} of {len(check['checks'])} error types shown. The Kaggle file itself had no missing values or duplicates.")

    # 8 — features
    best = {name: best_setup(clf, feature_set=name) for name in ("base", "selected", "all")}
    s = deck.slide("Simulated behaviour did not improve the prediction, so we left it out",
                   "This is a negative result and we report it. Simulated behaviour only repeats what the profile already says, plus noise. "
                   "The simpler model is also easier to run: it needs ten fields. With real transactions the answer may change, and the test can be repeated with one command.")
    deck.chart(s, column, ["Kaggle profile (10)", f"Selected ({len(selection['selected'])})", f"All ({selection['candidates']})"],
               {"PR-AUC": [best[k]["pr_auc"] for k in ("base", "selected", "all")]}, 0.6, 1.7, 6.3, 4.9, "Best cross-validated PR-AUC by feature set", "0.000", [MAIN, GREY, GREY], top=0.8)
    deck.text(s, f"{selection['candidates']} features built, {len(selection['selected'])} kept", 7.3, 1.85, 5.4, 0.5, size=20, bold=True)
    deck.text(s, [("Built: ", "recency, frequency, value, 3-month trends, logins, complaints, channel mix, account ratios"),
                  ("Selected: ", "drop constant columns, drop near-duplicates, keep what helps on unseen data"),
                  ("Imbalance: ", "SMOTE and class weights were tested; neither improved the ranking"),
                  ("No leakage: ", "split first; scaling, encoding and SMOTE learn from training folds only")], 7.3, 2.55, 5.4, 3.9, size=17, gap=12)
    deck.source(s, "Five-fold cross-validation on 8,000 training customers. PR-AUC of a random ranking: 0.20.")

    # 9 — model
    s = deck.slide(f"{clf['champion']['model_name']} finds far more churners than logistic regression",
                   "PR-AUC is our main measure because only one customer in five leaves. The choice was made on training data with cross-validation. "
                   "The test customers were scored once. Main drivers: number of products, age, activity.")
    names = [("xgboost", "XGBoost"), ("random_forest", "Random Forest"), ("logistic", "Logistic Regression"), ("dummy", "No model")]
    deck.chart(s, bar, [label for _, label in names], {"PR-AUC": [best_setup(clf, model=m)["pr_auc"] for m, _ in names]}, 0.6, 1.7, 5.7, 4.9,
               "Best cross-validated PR-AUC", "0.00", [MAIN, GREY, GREY, GREY], top=0.85)
    rows = [["On 2,000 test customers", "XGBoost" if clf["champion"]["model"] == "xgboost" else clf["champion"]["model_name"], "95% interval", "Logistic"]]
    for key, label in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("lift_10", "Lift, top 10%")]:
        low, high = clf["test_interval"][key]
        rows.append([label, f"{test[key]:.2f}", f"{low:.2f} to {high:.2f}", f"{base[key]:.2f}"])
    deck.table(s, rows, [2.7, 1.3, 1.7, 1.2], 6.7, 1.85, 6.03, 0.5, numeric=(1, 2, 3))
    deck.text(s, "Precision, recall and F1 use the 18.75% threshold. The accuracy of predicted probabilities was checked too: predicted and observed churn stay close.",
              6.7, 5.6, 6.03, 1.0, size=15)
    deck.source(s, "27 setups compared: 3 algorithms, 3 feature sets, 3 ways to handle imbalance.")

    # 10 — value
    low, high = success_sensitivity(top10)[1], success_sensitivity(top10)[3]
    s = deck.slide(f"Targeting by score makes the campaign worth {top10['net_value'] / everyone['net_value']:.0f} times as much",
                   "Contacting everyone roughly breaks even. With only 200 contacts available, the model nearly doubles the value of a logistic list. "
                   "The biggest uncertainty is the success rate, not the model.")
    policies = [("Contact everyone", everyone), ("Logistic, top 10%", campaign(clf, "Logistic")), ("Model, top 10%", top10), ("Model, top 20%", campaign(clf, "Model, top 20%")), ("Model, all above 18.75%", above)]
    deck.chart(s, bar, [f"{label} ({c['contacted']:,} contacts)" for label, c in policies], {"Net value": [c["net_value"] for _, c in policies]}, 0.6, 1.7, 8.0, 4.9,
               "Net value on 2,000 test customers (USD)", "$#,##0", [GREY, GREY, HOT, MAIN, MAIN], top=56000)
    deck.card(s, 8.95, 1.75, 3.78, 4.7)
    deck.text(s, "If the success rate is not 20%", 9.2, 2.0, 3.3, 0.7, size=18, bold=True)
    deck.text(s, [("10% success: ", f"${low[2]:,.0f}"), ("20% success: ", f"${top10['net_value']:,.0f}"), ("30% success: ", f"${high[2]:,.0f}")], 9.2, 2.9, 3.3, 1.5, size=17, gap=8)
    deck.text(s, "Net value of the top-10% list. This matters more than any modelling choice.", 9.2, 4.6, 3.3, 1.6, size=16)
    deck.source(s, "Assumes $1,200 lifetime value and $45 per contact.")

    # 11 — segments
    s = deck.slide(f"{_count_word(len(segments)).capitalize()} behaviour segments, with churn from {segments[-1]['churn_rate']:.0%} to {segments[0]['churn_rate']:.0%}",
                   f"K-Means on five behaviours. Stable when refitted ({next(k for k in seg['k_table'] if k['k'] == seg['k'])['stability']:.2f} agreement) but overlapping, so treat them as practical groups. "
                   "The segments use simulated behaviour. Adding the segment to the churn model did not improve it; its job is to choose the action.")
    deck.chart(s, bar, [g["segment"] for g in segments], {"Churn rate": [g["churn_rate"] for g in segments]}, 0.6, 1.65, 12.1, 2.55, "Churn rate by segment", "0.0%",
               [SEGMENT_THEME[g["segment"]] for g in segments if g["segment"] in SEGMENT_THEME], top=0.52)
    deck.table(s, [["Segment", "Customers", "Share of churners", "Transactions", "App logins", "Complaints", "Digital share"]]
               + [[g["segment"], f"{g['customers']:,}", f"{g['share_of_churners']:.0%}", f"{g['frequency_total']:,.0f}", f"{g['app_logins_total']:,.0f}", f"{g['complaint_count_6m']:.1f}", f"{g['digital_share']:.0%}"] for g in segments],
               [3, 1.3, 1.8, 1.5, 1.3, 1.3, 1.4], 0.6, 4.4, 12.13, 0.46, numeric=(1, 2, 3, 4, 5, 6))
    deck.source(s, "Simulated behaviour: 12 months, complaints 6 months. Medians for transactions and logins, means for complaints and digital share.")

    # 12 — strategy
    s = deck.slide("The score decides who to contact; the segment decides how",
                   "Go through one row in detail, then let the audience read the rest. In each segment we contact only people above the threshold. "
                   "A blanket offer to every Engaged Regular would lose money.")
    deck.table(s, [["Segment", "Action", "Channel", "Contact", "Net value", "Success measure"]]
               + [[g["segment"], g["action"], g["channel"], f"{results_by_segment[g['segment']]['contacted']} of {results_by_segment[g['segment']]['customers']}",
                   f"${results_by_segment[g['segment']]['net_value']:,.0f}", g["measure"]] for g in segments if g["segment"] in results_by_segment],
               [2.0, 4.0, 1.5, 1.2, 1.15, 2.5], 0.6, 1.75, 12.13, 0.92, numeric=(4,))
    deck.source(s, "Contact = customers above the 18.75% threshold among the 2,000 test customers. Same cost assumed for every channel.")

    # 13 — demo
    s = deck.slide("Demo: staff look up a customer and get a risk, a reason and an action",
                   "Demo script, about 2 minutes. 1) Look-up page: open the first customer, read risk, value, action and drivers. "
                   "2) Score a customer: use the default values, then switch to Active member and compare. 3) Call list: set 50 contacts, filter Germany, download the CSV. "
                   "4) Monitoring: open Month 5. Open the app five minutes early because free hosting goes to sleep. Keep this slide as the backup.")
    picture = s.shapes.add_picture(str(DOCS_DIR / "screenshots" / "lookup.png"), Inches(0.6), Inches(1.7), width=Inches(8.0))
    picture._element.nvPicPr.cNvPr.set("descr", "Staff app showing one customer's churn risk, expected value, segment, action and score drivers")
    deck.text(s, [("Staff app. ", "Look-up, new customer score, call list, segments, monitoring"), ("API. ", "Same scoring code as training; a test checks that the numbers match"),
                  ("Safeguards. ", "Rejects impossible inputs; refuses a changed model file"), ("Live link. ", LIVE_APP_URL or PENDING)], 9.0, 1.8, 3.73, 4.6, size=17, gap=14)

    # 14 — monitoring
    s = deck.slide("Monitoring raised the right alarm for each planted change",
                   "These months are simulated. Month 4: the customer mix changes, PSI rises, the model still works. Month 5: a rival offer changes behaviour, inputs look normal, "
                   "only labelled results show the problem. That is why we need both checks. Small changes can still be missed in one month.")
    history = mon["history"]
    deck.chart(s, XL_CHART_TYPE.LINE_MARKERS, [h["month"] for h in history],
               {"ROC-AUC": [h["performance"]["roc_auc"] for h in history], "Recall": [h["performance"]["recall"] for h in history]},
               0.6, 1.7, 6.6, 4.2, "Performance in six simulated months", "0.0", top=1.0, bottom=0.4, labels=False, legend=True)
    decision = {"ok": "No action", "warning": "Watch", "investigate": "Investigate", "retrain": "Retrain"}
    short = {"No change": "No change", "Back to normal": "Back to normal"}
    planted = {"Month 3": "More older and German customers", "Month 4": "Same, much stronger", "Month 5": "Rival offer"}
    deck.table(s, [["Month", "Planted change", "Score PSI", "Decision"]]
               + [[h["month"], planted.get(h["month"], short.get(h["scenario"], h["scenario"])), f"{h['score_psi']:.2f}", decision[h["decision"]]] for h in history],
               [1.2, 2.6, 1.1, 1.3], 7.5, 1.8, 5.23, 0.52, numeric=(2,))
    rates = {row["scenario"]: row for row in mon["alarm_rates"]}
    deck.text(s, [("Retrain ", "when ROC-AUC falls by more than 0.05 or recall by more than 0.10"), ("Investigate ", "when score PSI reaches 0.20 or 25% of features do")], 7.5, 5.65, 5.23, 1.2, size=15)
    deck.text(s, f"Limit: a rival offer that only 4% accept is caught in {rates['Rival offer, 4% accept']['retrain']:.0%} of months; at 8%, {rates['Rival offer, 8% accept']['retrain']:.0%}.", LEFT, 6.1, 6.6, 0.7, size=15)
    deck.source(s, "Simulated from held-out test customers, 1,000 per month.")

    # 15 — limits
    s = deck.slide("What these results cannot tell us",
                   "Do not rush this slide. If asked about fairness: removing gender costs almost nothing, removing age costs a lot, so age needs a compliance decision.")
    ablation = {a["variant"]: a["pr_auc"] for a in clf["sensitive_ablation"]}
    for i, (head, body) in enumerate([
        ("No dates", "Kaggle does not say when customers left. \"Next quarter\" is our reading, not a tested forecast."),
        ("Simulated behaviour", "Segments must be rebuilt on real transactions before anyone acts on them."),
        ("Risk is not effect", "We predict who leaves, not who stays because we call."),
        ("Assumed money", "One lifetime value and one contact cost for everyone."),
        ("Fairness", f"Dropping gender costs little (PR-AUC {ablation['Full model']:.3f} to {ablation['Without gender']:.3f}). Age and country need a compliance review."),
        ("Demo-level service", "The API has no login. Do not send it real customer data."),
    ]):
        x, y = 0.6 + (i % 3) * 4.14, 1.75 + (i // 3) * 2.5
        deck.card(s, x, y, 3.85, 2.25)
        deck.text(s, head, x + 0.25, y + 0.22, 3.35, 0.4, size=19, bold=True, color=HOT)
        deck.text(s, body, x + 0.25, y + 0.75, 3.35, 1.4, size=16)

    # 16 — ask
    s = deck.slide("Next step: a one-quarter pilot with a control group",
                   "Close with the decision we ask for: approve the pilot. The control group is what turns a prediction project into evidence.", dark=True)
    for i, (value_text, label) in enumerate([(f"{pilot_size(top10['precision'])}+", "customers per group, drawn at random from the top 10% by score"),
                                             ("1 quarter", "then compare churn between contacted and not contacted customers"),
                                             ("Go / no-go", "scale up only if the net value interval is above zero")]):
        deck.stat(s, value_text, label, 0.6 + i * 4.14, 1.9, 3.85, 2.2)
    deck.text(s, ["In parallel: collect dated churn events and real transactions, then refit both models",
                  "After the pilot: model the effect of contact directly, and set lifetime value per customer",
                  "Before real use: add access control and a compliance review of age and country"], LEFT, 4.6, 12, 2.0, size=19, color=WHITE, gap=12)

    properties = deck.file.core_properties
    properties.title, properties.author = "Digital bank churn: final presentation", ", ".join(TEAM_MEMBERS) or "Business Analytics project team"
    path.parent.mkdir(parents=True, exist_ok=True)
    deck.file.save(str(path))
    LOGGER.info("Wrote slides -> %s (%s slides)", path.name, len(deck.file.slides))
    return path


def _count_word(number: int) -> str:
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(number, str(number))


def _low() -> Any:
    """Keep category labels at the left edge when some bars are negative."""
    from pptx.enum.chart import XL_TICK_LABEL_POSITION

    return XL_TICK_LABEL_POSITION.LOW
