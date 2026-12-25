import numpy as np
import pandas as pd

from src.segmentation import ASSISTED, ENGAGED, LIGHT, QUIET, SEGMENT_FEATURES, UNHAPPY, BehaviourSegmenter, choose_k, name_clusters


def _centers(rows):
    return pd.DataFrame(rows, columns=["frequency_total", "monetary_total", "app_logins_total", "complaint_count_6m", "digital_share"])


def test_names_follow_the_profile_not_the_cluster_number():
    centers = _centers([[0.8, 0.8, 0.8, -0.5, 0.4], [-1.2, -1.2, -1.2, -0.3, -0.2], [0.1, 0.1, 0.0, 1.9, 0.0]])
    assert name_clusters(centers) == {0: ENGAGED, 1: QUIET, 2: UNHAPPY}
    assert name_clusters(centers.iloc[[2, 0, 1]].reset_index(drop=True)) == {0: UNHAPPY, 1: ENGAGED, 2: QUIET}


def test_no_segment_is_called_complainers_without_a_clear_complaint_peak():
    centers = _centers([[0.8, 0.8, 0.8, -0.2, 0.4], [-1.2, -1.2, -1.2, 0.5, -0.2], [0.1, 0.1, 0.0, 0.1, -1.0], [-0.2, -0.2, -0.2, 0.0, 0.7]])
    assert name_clusters(centers) == {0: ENGAGED, 1: QUIET, 2: ASSISTED, 3: LIGHT}


def test_segmenter_ignores_the_label_and_handles_missing_values(model_dataset):
    model = BehaviourSegmenter(4).fit(model_dataset)
    changed = model_dataset.assign(exited=1 - model_dataset["exited"])
    assert (BehaviourSegmenter(4).fit(changed).labels_ == model.labels_).all()
    row = pd.DataFrame([{name: np.nan for name in SEGMENT_FEATURES}])
    assert model.predict_names(row)[0] in set(model.names_.values())
    assert len(set(model.names_.values())) == 4


def test_choose_k_rejects_unstable_and_tiny_solutions():
    table = pd.DataFrame({
        "k": [2, 3, 4, 5, 6], "silhouette": [0.40, 0.30, 0.24, 0.25, 0.35],
        "stability": [0.99, 0.50, 0.95, 0.95, 0.90], "min_share": [0.30, 0.20, 0.15, 0.12, 0.02],
    })
    assert choose_k(table) == 5  # 2 too coarse, 3 unstable, 6 has a tiny group, 5 beats 4
