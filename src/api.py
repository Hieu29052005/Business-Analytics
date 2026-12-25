"""Module 6 — FastAPI application.

Run locally with ``uvicorn src.api:app --reload`` and open ``/docs``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from .config import VALID_RANGES
from .serving import ChurnService


def _range(column: str, **extra: Any) -> Any:
    low, high = VALID_RANGES[column]
    return Field(ge=low, le=high, **extra)


class Behaviour(BaseModel):
    """Behaviour over the last 12 months (complaints: 6 months). Needed for the segment only."""

    model_config = ConfigDict(extra="forbid")
    frequency_total: float = Field(ge=0, description="Transactions")
    monetary_total: float = Field(ge=0, description="Transaction value, USD")
    app_logins_total: float = Field(ge=0)
    complaint_count_6m: float = Field(ge=0)
    digital_share: float = Field(ge=0, le=1)


class CustomerProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "credit_score": 610, "geography": "Germany", "gender": "Female", "age": 48, "tenure": 3, "balance": 120000,
        "num_of_products": 1, "has_cr_card": 1, "is_active_member": 0, "estimated_salary": 85000,
        "behaviour": {"frequency_total": 120, "monetary_total": 16000, "app_logins_total": 70,
                      "complaint_count_6m": 3, "digital_share": 0.45},
    }})
    credit_score: float = _range("credit_score")
    geography: Literal["France", "Germany", "Spain"]
    gender: Literal["Female", "Male"]
    age: float = _range("age")
    tenure: float = _range("tenure")
    balance: float = _range("balance", description="USD")
    num_of_products: int = _range("num_of_products")
    has_cr_card: Literal[0, 1]
    is_active_member: Literal[0, 1]
    estimated_salary: float = _range("estimated_salary", description="USD per year")
    behaviour: Behaviour | None = None


class Driver(BaseModel):
    feature: str
    label: str
    value: Any
    effect: str
    contribution: float


class Decision(BaseModel):
    churn_probability: float
    risk_band: Literal["Low", "Medium", "High"]
    contact: bool
    expected_value: float
    segment: str | None
    recommended_action: str
    channel: str | None
    drivers: list[Driver]


app = FastAPI(
    title="Digital Bank Churn API",
    description="Churn risk, customer segment and recommended retention action. Course project; behaviour data is simulated.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_service() -> ChurnService:
    return ChurnService()


Service = Annotated[ChurnService, Depends(get_service)]


@app.get("/health")
def health(service: Service) -> dict[str, Any]:
    return {"status": "ok", "model": service.metadata["model"]["model_name"], "customers": len(service.customers)}


@app.get("/model")
def model(service: Service) -> dict[str, Any]:
    return service.model_info()


@app.post("/predict", response_model=Decision)
def predict(profile: CustomerProfile, service: Service) -> dict[str, Any]:
    behaviour = profile.behaviour.model_dump() if profile.behaviour else None
    return service.predict(profile.model_dump(exclude={"behaviour"}), behaviour)


@app.get("/customers")
def call_list(
    service: Service,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    segment: str | None = None,
    country: Literal["France", "Germany", "Spain"] | None = None,
) -> list[dict[str, Any]]:
    """Customers above the break-even score, best expected value first."""
    return service.call_list(limit, segment, country)


@app.get("/customers/{customer_id}")
def customer(customer_id: int, service: Service) -> dict[str, Any]:
    record = service.customer(customer_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return record


@app.get("/segments")
def segments(service: Service) -> list[dict[str, Any]]:
    return service.segments()


@app.get("/monitoring")
def monitoring(service: Service) -> dict[str, Any]:
    return service.monitoring()
