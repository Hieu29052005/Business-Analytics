"""Command-line orchestration for Modules 1-4.

Usage
-----
python -m src.run_pipeline all
python -m src.run_pipeline generate
python -m src.run_pipeline clean
python -m src.run_pipeline eda
python -m src.run_pipeline features
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .cleaning import run_cleaning
from .config import (
    BASE_DATA_PATH,
    CLEANED_BASE_PATH,
    MODEL_DATASET_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SYNTHETIC_DIR,
    ensure_directories,
)
from .data_dictionary import write_data_dictionary
from .data_generation import (
    generate_synthetic_data,
    load_or_create_base,
    load_synthetic_tables,
    run_data_generation,
    save_synthetic_tables,
    write_business_understanding_doc,
)
from .eda import run_eda
from .features import run_feature_engineering
from .pipeline import run_pipeline_smoke_test
from .utils import get_logger, save_json
from .validation import validate_all

LOGGER = get_logger(__name__)

CLEAN_TABLE_PATHS = {
    "transactions": PROCESSED_DIR / "transactions_clean.parquet",
    "engagement_monthly": PROCESSED_DIR / "engagement_monthly_clean.parquet",
    "complaints": PROCESSED_DIR / "complaints_clean.parquet",
    "channel_usage": PROCESSED_DIR / "channel_usage_clean.parquet",
}


def _save_cleaned(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    base.to_parquet(CLEANED_BASE_PATH, index=False)
    for name, table in tables.items():
        table.to_parquet(CLEAN_TABLE_PATHS[name], index=False)
    LOGGER.info("Saved cleaned datasets to %s", PROCESSED_DIR)


def _load_cleaned() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if not CLEANED_BASE_PATH.exists() or not all(path.exists() for path in CLEAN_TABLE_PATHS.values()):
        raise FileNotFoundError(
            "Cleaned datasets not found. Run `python -m src.run_pipeline clean` first."
        )
    base = pd.read_parquet(CLEANED_BASE_PATH)
    tables = {name: pd.read_parquet(path) for name, path in CLEAN_TABLE_PATHS.items()}
    return base, tables


def _load_or_clean() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any] | None]:
    try:
        base, tables = _load_cleaned()
        LOGGER.info("Loaded cleaned datasets from disk")
        return base, tables, None
    except FileNotFoundError:
        LOGGER.info("Cleaned datasets not found; running cleaning now")
        raw_base, _ = load_or_create_base()
        raw_tables = load_synthetic_tables()
        if not raw_tables:
            LOGGER.info("Synthetic tables not found; generating them now")
            raw_tables = generate_synthetic_data(raw_base)
            save_synthetic_tables(raw_tables)
        validate_all(raw_base, raw_tables)
        base, tables, cleaning_log = run_cleaning(raw_base, raw_tables)
        _save_cleaned(base, tables)
        return base, tables, cleaning_log


def run_generate() -> dict[str, Any]:
    result = run_data_generation()
    base, _ = load_or_create_base()
    tables = load_synthetic_tables()
    validate_all(base, tables)
    return result


def run_clean() -> dict[str, Any]:
    raw_base, _ = load_or_create_base()
    raw_tables = load_synthetic_tables()
    if not raw_tables:
        LOGGER.info("Synthetic tables not found; generating them now")
        raw_tables = generate_synthetic_data(raw_base)
        save_synthetic_tables(raw_tables)
    validation = validate_all(raw_base, raw_tables)
    base, tables, cleaning_log = run_cleaning(raw_base, raw_tables)
    _save_cleaned(base, tables)
    return {
        "validation_ok": validation["ok"],
        "base_rows": int(len(base)),
        "base_churn_rate": float(base["exited"].mean()),
        "cleaning_log": str(REPORTS_DIR / "cleaning_log.md"),
    }


def run_eda_stage() -> dict[str, Any]:
    base, tables, _ = _load_or_clean()
    return run_eda(base, tables)


def run_features_stage() -> dict[str, Any]:
    base, tables, _ = _load_or_clean()
    dataset, feature_summary = run_feature_engineering(base, tables)
    pipeline_summary = run_pipeline_smoke_test(dataset)
    return {"features": feature_summary, "pipeline": pipeline_summary}


def run_all() -> dict[str, Any]:
    started = time.time()
    ensure_directories()

    LOGGER.info("=" * 70)
    LOGGER.info("STEP 1/4 — Business understanding & synthetic data generation")
    LOGGER.info("=" * 70)
    generation = run_data_generation()

    # Reload the persisted artifacts so every stage uses exactly what a
    # teammate would get after a fresh clone.
    base, _ = load_or_create_base()
    tables = load_synthetic_tables()
    validation = validate_all(base, tables)

    LOGGER.info("=" * 70)
    LOGGER.info("STEP 2/4 — Cleaning")
    LOGGER.info("=" * 70)
    cleaned_base, cleaned_tables, cleaning_log = run_cleaning(base, tables)
    _save_cleaned(cleaned_base, cleaned_tables)

    LOGGER.info("=" * 70)
    LOGGER.info("STEP 3/4 — EDA")
    LOGGER.info("=" * 70)
    eda = run_eda(cleaned_base, cleaned_tables)

    LOGGER.info("=" * 70)
    LOGGER.info("STEP 4/4 — Feature engineering & pipeline smoke test")
    LOGGER.info("=" * 70)
    dataset, feature_summary = run_feature_engineering(cleaned_base, cleaned_tables)
    pipeline_summary = run_pipeline_smoke_test(dataset)

    elapsed = time.time() - started
    summary = {
        "generation": generation,
        "validation": validation,
        "cleaning": {
            "base_before": cleaning_log["base"]["before"],
            "base_after": cleaning_log["base"]["after"],
            "churn_rate": cleaning_log["base"]["churn_rate"],
        },
        "eda": eda,
        "features": feature_summary,
        "pipeline": pipeline_summary,
        "elapsed_seconds": round(elapsed, 2),
        "artifacts": {
            "model_dataset": str(MODEL_DATASET_PATH),
            "cleaned_base": str(CLEANED_BASE_PATH),
            "data_dictionary": generation["data_dictionary"],
            "eda_report": eda["output_path"],
        },
    }
    save_json(REPORTS_DIR / "run_summary.json", summary)
    LOGGER.info("Finished Modules 1-4 in %.1f seconds", elapsed)
    LOGGER.info("Artifacts: %s", summary["artifacts"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Modules 1-4 of the churn project.")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "generate", "clean", "eda", "features"],
        help="Pipeline stage to run (default: all).",
    )
    args = parser.parse_args()

    ensure_directories()
    if args.stage == "all":
        run_all()
    elif args.stage == "generate":
        result = run_generate()
        LOGGER.info("Generate stage complete: %s", result["tables"])
    elif args.stage == "clean":
        result = run_clean()
        LOGGER.info("Clean stage complete: %s", result)
    elif args.stage == "eda":
        result = run_eda_stage()
        LOGGER.info("EDA stage complete: %s insights, figures=%s", result["insights"], len(result["figures"]))
    elif args.stage == "features":
        result = run_features_stage()
        LOGGER.info("Feature stage complete: %s", result["pipeline"])
    else:  # pragma: no cover - argparse protects this
        parser.error(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
