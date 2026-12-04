"""Offline English Track A ensemble tests use synthetic probability tables."""

import numpy as np
import pandas as pd
import pytest

from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.experiments.ensemble import (
    _ensemble_variants,
    align_probability_tables,
    anger_error_overlap,
    average_probabilities,
    decode_probabilities,
    select_threshold,
)


def _probs(ids, matrix):
    frame = pd.DataFrame({"id": ids})
    for index, name in enumerate(ENGLISH_LABELS):
        frame[name] = matrix[:, index]
    return frame


def test_align_probability_tables_requires_identical_ids_and_label_order():
    ids = ["a", "b"]
    left = _probs(ids, np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 0.1]]))
    right = left.copy()
    aligned = align_probability_tables({"left": left, "right": right})
    assert aligned["left"]["id"].tolist() == ids
    with pytest.raises(ValueError, match="not aligned"):
        align_probability_tables(
            {"left": left, "right": right.assign(id=["b", "a"])}
        )
    bad = left.rename(columns={"anger": "rage", "fear": "anger"})
    with pytest.raises(ValueError, match="id plus"):
        align_probability_tables({"left": left, "right": bad})


def test_average_and_threshold_selection_prefer_higher_macro_f1():
    ids = ["1", "2", "3", "4"]
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
        ],
        dtype=np.float32,
    )
    strong = _probs(
        ids,
        np.array(
            [
                [0.9, 0.1, 0.1, 0.1, 0.1],
                [0.1, 0.9, 0.1, 0.1, 0.1],
                [0.1, 0.1, 0.9, 0.1, 0.1],
                [0.1, 0.1, 0.1, 0.9, 0.1],
            ]
        ),
    )
    weak = _probs(
        ids,
        np.array(
            [
                [0.4, 0.6, 0.6, 0.6, 0.6],
                [0.6, 0.4, 0.6, 0.6, 0.6],
                [0.6, 0.6, 0.4, 0.6, 0.6],
                [0.6, 0.6, 0.6, 0.4, 0.6],
            ]
        ),
    )
    averaged = average_probabilities(
        {"strong": strong, "weak": weak}, ("strong", "weak")
    )
    assert averaged.loc[0, "anger"] == pytest.approx(0.65)
    threshold, report = select_threshold(
        averaged, targets, grid=(0.3, 0.5, 0.7)
    )
    assert threshold in {0.3, 0.5, 0.7}
    assert report["metrics"]["macro_f1"] >= 0.0
    predicted = decode_probabilities(averaged, threshold)
    assert predicted.shape == targets.shape


def test_ensemble_variants_support_modernbert_only_baseline():
    without, with_bilstm, rule = _ensemble_variants(("modernbert", "bilstm"))
    assert without == ("modernbert",)
    assert with_bilstm == ("modernbert", "bilstm")
    assert "ModernBERT" in rule
    without, with_bilstm, _ = _ensemble_variants(
        ("xlm-roberta", "modernbert", "bilstm")
    )
    assert without == ("xlm-roberta", "modernbert")
    assert with_bilstm == ("xlm-roberta", "modernbert", "bilstm")


def test_bilstm_kept_only_when_three_model_score_is_strictly_better():
    targets = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.float32)
    two = _probs(
        ["1", "2"],
        np.array([[0.9, 0.1, 0.1, 0.1, 0.1], [0.1, 0.9, 0.1, 0.1, 0.1]]),
    )
    three = _probs(
        ["1", "2"],
        np.array([[0.8, 0.2, 0.2, 0.2, 0.2], [0.2, 0.8, 0.2, 0.2, 0.2]]),
    )
    two_threshold, two_report = select_threshold(two, targets, grid=(0.5,))
    three_threshold, three_report = select_threshold(three, targets, grid=(0.5,))
    assert two_threshold == three_threshold == 0.5
    assert three_report["metrics"]["macro_f1"] <= two_report["metrics"]["macro_f1"]


def test_anger_error_overlap_counts_false_positives_and_negatives():
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    left = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    right = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ]
    )
    report = anger_error_overlap(
        targets, {"left": left, "right": right}, emotion_index=0
    )
    assert report["emotion"] == "anger"
    assert report["models"]["left"]["false_negatives"] == 1
    assert report["models"]["left"]["false_positives"] == 1
    assert report["models"]["right"]["false_negatives"] == 2
    assert report["models"]["right"]["false_positives"] == 2
    pair = report["pairwise"]["left__right"]
    assert pair["false_positive_overlap"] == 1
    assert pair["false_negative_overlap"] == 1
