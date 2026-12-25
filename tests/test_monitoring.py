import numpy as np
import pandas as pd
import pytest

from src.monitoring import MONITORED, SCORE, evaluate_batch, performance, population_stability_index, simulate_batch


@pytest.fixture(scope="module")
def scored(model_dataset):
    rng = np.random.default_rng(5)
    noise = rng.normal(scale=0.15, size=len(model_dataset))
    p = np.clip(0.2 + 0.5 * model_dataset["exited"] + noise, 0.01, 0.99)
    big = pd.concat([model_dataset.assign(**{SCORE: p})] * 4, ignore_index=True)
    return big[[*MONITORED, "exited", SCORE]]


def test_psi_matches_a_hand_calculation():
    reference, current = pd.Series(["a"] * 50 + ["b"] * 50), pd.Series(["a"] * 80 + ["b"] * 20)
    expected = 0.3 * np.log(0.8 / 0.5) - 0.3 * np.log(0.2 / 0.5)
    assert population_stability_index(reference, current) == pytest.approx(expected)
    assert population_stability_index(reference, reference) == pytest.approx(0)


def test_psi_handles_new_categories_and_out_of_range_values():
    assert population_stability_index(pd.Series(["a"] * 100), pd.Series(["z"] * 100)) > 1
    assert population_stability_index(pd.Series(np.arange(1000.0)), pd.Series(np.arange(1000.0) + 5_000)) > 1


def test_triggers(scored):
    baseline = performance(scored)
    rng = np.random.default_rng(0)
    assert evaluate_batch(scored, simulate_batch(scored, "stable", rng), baseline)["decision"] == "ok"
    assert evaluate_batch(scored, simulate_batch(scored, "concept", rng), baseline)["decision"] == "retrain"
    shifted = scored.assign(**{SCORE: (scored[SCORE] + 0.4).clip(upper=0.99)}).drop(columns="exited")
    result = evaluate_batch(scored, shifted, baseline)
    assert result["decision"] == "investigate" and result["performance"] is None  # works before labels arrive
    assert evaluate_batch(scored, scored.head(100), baseline)["decision"] == "insufficient"
