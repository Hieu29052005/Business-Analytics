"""The API and the staff app, running on the committed artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import serving
from src.api import CustomerProfile, app
from src.config import MODEL_DATASET_PATH, MODEL_METADATA_PATH

pytestmark = pytest.mark.skipif(not MODEL_METADATA_PATH.exists(), reason="run the train stage first")
EXAMPLE = CustomerProfile.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def service():
    return serving.ChurnService()


def test_health_and_docs(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/openapi.json").status_code == 200


def test_predict_returns_a_consistent_decision(client):
    body = client.post("/predict", json=EXAMPLE).json()
    p = body["churn_probability"]
    assert body["contact"] == (p >= 0.1875)
    assert body["expected_value"] == pytest.approx(p * 240 - 45, abs=0.05)
    assert body["segment"] and len(body["drivers"]) == 4
    without = client.post("/predict", json={**EXAMPLE, "behaviour": None}).json()
    assert without["segment"] is None and without["churn_probability"] == p


@pytest.mark.parametrize("change", [{"age": 500}, {"geography": "Italy"}, {"unknown": 1}, {"balance": -1}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_lookup_and_call_list(client):
    rows = client.get("/customers", params={"limit": 20, "country": "Germany"}).json()
    assert len(rows) == 20 and {r["geography"] for r in rows} == {"Germany"}
    values = [r["expected_value"] for r in rows]
    assert values == sorted(values, reverse=True) and min(values) > 0
    assert client.get(f"/customers/{rows[0]['customer_id']}").json()["segment"] == rows[0]["segment"]
    assert client.get("/customers/1").status_code == 404


def test_serving_scores_match_training_scores(service):
    """Raw profiles sent to the service must give the scores stored at training time."""
    stored = service.customers[service.customers["split"] == "test"].head(200)
    np.testing.assert_allclose(service.score(stored[serving.PROFILE_FIELDS]), stored["churn_probability"], atol=1e-4)
    dataset = pd.read_parquet(MODEL_DATASET_PATH).set_index("customer_id").loc[stored.index]
    np.testing.assert_allclose(service.model.predict_proba(dataset[service.features])[:, 1], stored["churn_probability"], atol=1e-4)


def test_drivers_add_up_to_the_score(service):
    row = service.customers.iloc[[0]]
    total = sum(d["contribution"] for d in service.explain(row, top=50))
    p = float(service.score(row)[0])
    other = service.customers.iloc[[1]]
    difference = np.log(p / (1 - p)) - (lambda q: np.log(q / (1 - q)))(float(service.score(other)[0]))
    assert total - sum(d["contribution"] for d in service.explain(other, top=50)) == pytest.approx(difference, abs=0.02)


def test_changed_model_file_is_refused(tmp_path, monkeypatch):
    fake = tmp_path / "churn_model.joblib"
    fake.write_bytes(b"not the model")
    monkeypatch.setattr(serving, "CHURN_MODEL_PATH", fake)
    with pytest.raises(ValueError, match="does not match"):
        serving.ChurnService()


@pytest.mark.parametrize("page", ["lookup_page", "score_page", "call_list_page", "segments_page", "monitoring_page"])
def test_every_app_page_renders(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("API_URL", raising=False)
    path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    source = path.read_text(encoding="utf-8").replace("navigation.run()", f"{page}()").replace("__file__", repr(str(path)))
    result = AppTest.from_string(source, default_timeout=60).run()
    if page == "score_page":
        result.button[0].click().run()
    assert not result.exception
