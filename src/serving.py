"""Module 6 — the scoring service behind the API, the staff app and monitoring.

Everything needed at run time is loaded from committed artifacts: two models,
one metadata file and the scored customer table. Nothing is trained here.
"""

from __future__ import annotations

import hashlib
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import (
    BREAK_EVEN_PROBABILITY,
    CHURN_MODEL_PATH,
    ID_COL,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    PROCESSED_DIR,
    RETENTION_CAMPAIGN_COST_USD,
    SCORED_CUSTOMERS_PATH,
    SEGMENTER_PATH,
    TARGET,
    VALUE_PER_CONTACTED_CHURNER_USD,
)
from .features import add_derived_features
from .segmentation import SEGMENT_FEATURES, playbook_for
from .utils import get_logger, load_json, save_json

LOGGER = get_logger(__name__)

PROFILE_FIELDS = [
    "credit_score", "geography", "gender", "age", "tenure", "balance",
    "num_of_products", "has_cr_card", "is_active_member", "estimated_salary",
]
HIGH_RISK = 0.50
FEATURE_LABELS = {
    "credit_score": "Credit score", "geography": "Country", "gender": "Gender", "age": "Age",
    "tenure": "Years with the bank", "balance": "Balance", "num_of_products": "Number of products",
    "has_cr_card": "Credit card", "is_active_member": "Activity status", "estimated_salary": "Estimated salary",
}


def risk_band(probability: float) -> str:
    if probability >= HIGH_RISK:
        return "High"
    return "Medium" if probability >= BREAK_EVEN_PROBABILITY else "Low"


def contact_value(probability: Any) -> Any:
    """Expected net value in USD of contacting a customer with this churn probability."""
    return probability * VALUE_PER_CONTACTED_CHURNER_USD - RETENTION_CAMPAIGN_COST_USD


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(scored: pd.DataFrame, classification: dict[str, Any], segmentation: dict[str, Any]) -> dict[str, Any]:
    """Save the scored customer table and the metadata that ties the artifacts together."""
    columns = [ID_COL, *PROFILE_FIELDS, *SEGMENT_FEATURES, "segment", "churn_probability", "split", TARGET]
    # Any engineered feature the model needs is kept so the API can explain stored customers too.
    columns += [c for c in classification["champion"]["features"] if c not in columns]
    table = scored[columns].copy()
    table["risk_band"] = table["churn_probability"].map(risk_band)
    table["expected_value"] = contact_value(table["churn_probability"]).round(2)
    table["churn_probability"] = table["churn_probability"].round(4)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(SCORED_CUSTOMERS_PATH, index=False)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": classification["champion"],
        "threshold": classification["threshold"],
        "test_metrics": classification["test"],
        "segments": [row["segment"] for row in segmentation["segments"]],
        "sha256": {path.name: _sha256(path) for path in (CHURN_MODEL_PATH, SEGMENTER_PATH)},
        "versions": {"python": platform.python_version(),
                     **{name: version(name) for name in ("scikit-learn", "xgboost", "pandas", "numpy")}},
    }
    save_json(MODEL_METADATA_PATH, metadata)
    LOGGER.info("Wrote serving bundle: %s customers", f"{len(table):,}")
    return metadata


class ChurnService:
    """Score, explain and look up customers."""

    def __init__(self) -> None:
        missing = [p.name for p in (MODEL_METADATA_PATH, CHURN_MODEL_PATH, SEGMENTER_PATH, SCORED_CUSTOMERS_PATH) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing {missing}. Run `python -m src.run_pipeline all` first.")
        self.metadata = load_json(MODEL_METADATA_PATH)
        for path in (CHURN_MODEL_PATH, SEGMENTER_PATH):
            # joblib files can execute code when loaded, so refuse one that is not the file we built.
            if _sha256(path) != self.metadata["sha256"][path.name]:
                raise ValueError(f"{path.name} does not match models/metadata.json. Re-run the train stage.")
        self.model = joblib.load(CHURN_MODEL_PATH)
        self.segmenter = joblib.load(SEGMENTER_PATH)
        self.features: list[str] = self.metadata["model"]["features"]
        self.customers = pd.read_parquet(SCORED_CUSTOMERS_PATH).set_index(ID_COL, drop=False).rename_axis(None)

    # -- scoring -----------------------------------------------------------
    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Churn probability for rows holding at least the Kaggle profile fields."""
        frame = add_derived_features(frame).reindex(columns=self.features)
        return self.model.predict_proba(frame)[:, 1]

    def explain(self, frame: pd.DataFrame, top: int = 4) -> list[dict[str, Any]]:
        """Largest contributions for one row (exact TreeSHAP, in log-odds). Empty for other model types."""
        classifier = self.model.named_steps["classifier"]
        if type(classifier).__name__ != "XGBClassifier":
            return []
        import xgboost as xgb

        row = add_derived_features(frame).reindex(columns=self.features)
        preprocessor = self.model.named_steps["preprocessor"]
        encoded = preprocessor.transform(row)
        contributions = classifier.get_booster().predict(xgb.DMatrix(encoded), pred_contribs=True)[0][:-1]
        totals: dict[str, float] = {}
        for name, value in zip(preprocessor.get_feature_names_out(), contributions):
            source = max((f for f in self.features if name == f or name.startswith(f"{f}_")), key=len)
            totals[source] = totals.get(source, 0.0) + float(value)
        ranked = sorted(totals.items(), key=lambda item: -abs(item[1]))[:top]
        return [
            {"feature": name, "label": FEATURE_LABELS.get(name, name), "value": _plain(row.iloc[0][name]),
             "effect": "raises risk" if value > 0 else "lowers risk", "contribution": round(value, 3)}
            for name, value in ranked
        ]

    def predict(self, profile: dict[str, Any], behaviour: dict[str, Any] | None = None) -> dict[str, Any]:
        """Score one customer; the segment needs the behavioural fields."""
        frame = pd.DataFrame([{**profile, **(behaviour or {})}])
        segment = str(self.segmenter.predict_names(frame)[0]) if behaviour else None
        return self._decision(float(self.score(frame)[0]), segment, frame)

    def _decision(self, probability: float, segment: str | None, frame: pd.DataFrame) -> dict[str, Any]:
        contact = probability >= self.metadata["threshold"]
        play = playbook_for(segment) if segment else None
        if not contact:
            action = "No retention offer: the expected value of a contact is negative"
        else:
            action = play["action"] if play else "Standard retention offer; add behaviour data to choose the segment action"
        return {
            "churn_probability": round(probability, 4), "risk_band": risk_band(probability), "contact": bool(contact),
            "expected_value": round(float(contact_value(probability)), 2), "segment": segment, "recommended_action": action,
            "channel": play["channel"] if play and contact else None, "drivers": self.explain(frame),
        }

    # -- look-ups ----------------------------------------------------------
    def customer(self, customer_id: int) -> dict[str, Any] | None:
        """Stored profile and score. Training customers show their out-of-fold score."""
        if customer_id not in self.customers.index:
            return None
        row = self.customers.loc[[customer_id]]
        record = {name: _plain(row.iloc[0][name]) for name in [ID_COL, *PROFILE_FIELDS, *SEGMENT_FEATURES]}
        return {**record, **self._decision(float(row.iloc[0]["churn_probability"]), row.iloc[0]["segment"], row)}

    def call_list(self, limit: int = 50, segment: str | None = None, country: str | None = None) -> list[dict[str, Any]]:
        """Customers worth contacting, best expected value first."""
        table = self.customers[self.customers["churn_probability"] >= self.metadata["threshold"]]
        if segment:
            table = table[table["segment"] == segment]
        if country:
            table = table[table["geography"] == country]
        table = table.sort_values(["expected_value", ID_COL], ascending=[False, True]).head(limit)
        columns = [ID_COL, "geography", "age", "num_of_products", "is_active_member", "balance",
                   "segment", "churn_probability", "risk_band", "expected_value"]
        return [{key: _plain(value) for key, value in row.items()} for row in table[columns].to_dict("records")]

    def segments(self) -> list[dict[str, Any]]:
        return load_json(METRICS_DIR / "segmentation.json")["segments"]

    def monitoring(self) -> dict[str, Any]:
        path = METRICS_DIR / "monitoring.json"
        return load_json(path) if path.exists() else {}

    def model_info(self) -> dict[str, Any]:
        return {key: self.metadata[key] for key in ("created_at", "model", "threshold", "test_metrics", "segments", "versions")}


def _plain(value: Any) -> Any:
    """Convert numpy scalars so FastAPI and Streamlit can serialise them."""
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and math.isnan(value) else value
