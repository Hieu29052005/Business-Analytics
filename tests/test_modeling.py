import numpy as np
import pandas as pd
import pytest

from src.config import BREAK_EVEN_PROBABILITY
from src.feature_selection import select_features
from src.modeling import choose_champion, classification_metrics, cross_validate, expected_value, lift_at, make_pipeline
from src.pipeline import split_ids


def test_break_even_and_expected_value():
    assert BREAK_EVEN_PROBABILITY == pytest.approx(0.1875)
    # one churner (240 of value) and three contacts (45 each)
    assert expected_value([1, 0, 0, 1], [True, True, True, False]) == pytest.approx(105)


def test_lift_uses_the_highest_scores():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)
    assert lift_at(y, p, 0.10) == pytest.approx(5.0)


def test_selection_drops_constant_duplicate_and_noise():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=800)
    y = pd.Series((signal + rng.normal(scale=0.6, size=800) > 0.8).astype(int))
    X = pd.DataFrame({"signal": signal, "copy": signal * 3 + 1, "constant": 1, "noise": rng.normal(size=800)})
    result = select_features(X, y, folds=3, repeats=2)
    assert result["selected"][0] in {"signal", "copy"}
    assert len({"signal", "copy"} & set(result["selected"])) == 1
    assert "near-constant" in result["dropped"]["constant"]


def test_one_standard_error_rule_prefers_fewer_features():
    results = pd.DataFrame([
        {"model": "a", "feature_set": "all", "pr_auc": 0.70, "pr_auc_se": 0.02, "brier": 0.10},
        {"model": "b", "feature_set": "base", "pr_auc": 0.69, "pr_auc_se": 0.02, "brier": 0.11},
        {"model": "c", "feature_set": "base", "pr_auc": 0.60, "pr_auc_se": 0.02, "brier": 0.01},
    ])
    assert choose_champion(results)["model"] == "b"


@pytest.mark.parametrize("name", ["logistic", "random_forest", "xgboost"])
@pytest.mark.parametrize("imbalance", ["none", "class_weight", "smote"])
def test_every_candidate_trains_and_returns_probabilities(model_dataset, name, imbalance):
    train, test = split_ids(model_dataset)
    columns = ["age", "num_of_products", "balance", "geography"]
    params = {} if name == "logistic" else {"n_estimators": 20}
    model = make_pipeline(name, imbalance, params).fit(train[columns], train["exited"])
    p = model.predict_proba(test[columns])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert set(classification_metrics(test["exited"], p, 0.2)) >= {"roc_auc", "pr_auc", "recall", "lift_10"}


def test_out_of_fold_rows_are_not_seen_in_training(model_dataset):
    """Random labels must score near 0.5; a leak would push the score well above."""
    rng = np.random.default_rng(3)
    X = model_dataset[["age", "balance", "credit_score"]].reset_index(drop=True)
    y = pd.Series(rng.integers(0, 2, len(X)))
    order = rng.permutation(len(X))
    folds = [(np.setdiff1d(order, part), part) for part in np.array_split(order, 4)]
    _, scores = cross_validate(X, y, "random_forest", "none", folds, [list(X.columns)] * 4, {"n_estimators": 50})
    assert scores["roc_auc"].mean() < 0.62
