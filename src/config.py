"""Central configuration for the Customer Churn & Segmentation project.

All paths are resolved relative to the repository root so the project can be
run from any working directory.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
MODELS_DIR = PROJECT_ROOT / "models"

BASE_DATA_PATH = RAW_DIR / "bank_churn.csv"
BASE_SOURCE_MARKER = RAW_DIR / ".base_source"
CLEANED_BASE_PATH = PROCESSED_DIR / "base_clean.parquet"
MODEL_DATASET_PATH = PROCESSED_DIR / "model_dataset.parquet"
CLEANING_LOG_PATH = REPORTS_DIR / "cleaning_log.md"
DATA_DICTIONARY_MD = REPORTS_DIR / "data_dictionary.md"
DATA_DICTIONARY_XLSX = REPORTS_DIR / "data_dictionary.xlsx"
EDA_INSIGHTS_PATH = REPORTS_DIR / "eda_insights.md"
FEATURE_SUMMARY_PATH = REPORTS_DIR / "feature_summary.md"
PIPELINE_SUMMARY_PATH = REPORTS_DIR / "pipeline_summary.md"
FEATURE_SELECTION_PATH = REPORTS_DIR / "feature_selection.md"
MODEL_REPORT_PATH = REPORTS_DIR / "model_report.md"
SEGMENT_REPORT_PATH = REPORTS_DIR / "segmentation_report.md"
MONITORING_REPORT_PATH = REPORTS_DIR / "monitoring_report.md"
METRICS_DIR = REPORTS_DIR / "metrics"  # machine-readable results used by the app, report and slides
FINAL_REPORT_PATH = REPORTS_DIR / "final_report.pdf"
SLIDES_PATH = REPORTS_DIR / "final_slides.pptx"

CHURN_MODEL_PATH = MODELS_DIR / "churn_model.joblib"
SEGMENTER_PATH = MODELS_DIR / "segmenter.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "metadata.json"
SCORED_CUSTOMERS_PATH = PROCESSED_DIR / "scored_customers.parquet"

# Shown in the report and slides. Fill in, then run `python -m src.run_pipeline report`.
TEAM_MEMBERS: list[str] = []
LIVE_APP_URL = ""
LIVE_API_URL = ""

SYNTHETIC_TABLES = {
    "transactions": "transactions.csv",
    "engagement_monthly": "engagement_monthly.csv",
    "complaints": "complaints.csv",
    "channel_usage": "channel_usage.csv",
}

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_CUSTOMERS = 10_000
N_MONTHS = 12

# ---------------------------------------------------------------------------
# Schema / business constants
# ---------------------------------------------------------------------------
ID_COL = "customer_id"
TARGET = "exited"

# Kaggle base dataset columns used by the model.
BASE_NUMERIC_FEATURES = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "has_cr_card",
    "is_active_member",
    "estimated_salary",
]
BASE_CATEGORICAL_FEATURES = ["geography", "gender"]

# Columns that must never be used as model features.
NON_FEATURE_COLUMNS = ["customer_id", "surname", "rownumber"]

# Business assumptions (documented in docs/business_problem.md).
AVG_CLV_USD = 1_200.0
RETENTION_CAMPAIGN_COST_USD = 45.0
RETENTION_SUCCESS_RATE = 0.20
OBSERVATION_QUARTER_MONTHS = 3
VALUE_PER_CONTACTED_CHURNER_USD = AVG_CLV_USD * RETENTION_SUCCESS_RATE
BREAK_EVEN_PROBABILITY = RETENTION_CAMPAIGN_COST_USD / VALUE_PER_CONTACTED_CHURNER_USD
CONTACT_CAPACITY = 0.10  # share of customers a retention team can contact per cycle

# ---------------------------------------------------------------------------
# Modelling (Module 5)
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20
CV_FOLDS = 5
N_JOBS = 4  # leaves cores free on a laptop

# ---------------------------------------------------------------------------
# Monitoring triggers (Module 7)
# ---------------------------------------------------------------------------
PSI_WARNING = 0.10
PSI_ALERT = 0.20
DRIFT_SHARE_ALERT = 0.25  # share of features in alert that triggers a review
AUC_DROP_ALERT = 0.05
RECALL_DROP_ALERT = 0.10
MIN_BATCH_SIZE = 500

# Valid ranges used by validation / cleaning.
VALID_RANGES = {
    "credit_score": (300, 900),
    "age": (18, 100),
    "tenure": (0, 10),
    "balance": (0, 1_000_000),
    "num_of_products": (1, 4),
    "has_cr_card": (0, 1),
    "is_active_member": (0, 1),
    "estimated_salary": (0, 1_000_000),
}


def ensure_directories() -> None:
    """Create every directory the pipeline writes to."""
    for path in (
        RAW_DIR,
        SYNTHETIC_DIR,
        PROCESSED_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        DOCS_DIR,
        MODELS_DIR,
        METRICS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
