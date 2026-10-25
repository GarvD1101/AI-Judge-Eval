"""Tests for evaluation metrics and statistical calculations."""
import numpy as np
import pytest


def compute_rates(verdicts: list[int], labels: list[bool]):
    # verdicts: 1 for pass, 0 for fail
    # labels: True for pass, False for fail
    v = np.array(verdicts)
    l = np.array(labels)

    neg_mask = (l == False)
    pos_mask = (l == True)

    false_pass = float(np.mean(v[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    false_fail = float(np.mean(v[pos_mask] == 0)) if np.any(pos_mask) else 0.0
    balanced_acc = 1.0 - 0.5 * (false_pass + false_fail)

    return false_pass, false_fail, balanced_acc


def cohen_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Compute Cohen's kappa for binary classification."""
    t = np.array(y_true)
    p = np.array(y_pred)
    n = len(t)
    if n == 0:
        return 0.0
    po = np.mean(t == p)
    # Expected agreement
    p_true_1 = np.mean(t == 1)
    p_true_0 = 1.0 - p_true_1
    p_pred_1 = np.mean(p == 1)
    p_pred_0 = 1.0 - p_pred_1
    pe = (p_true_1 * p_pred_1) + (p_true_0 * p_pred_0)
    if pe == 1.0:
        return 1.0
    return float((po - pe) / (1.0 - pe))


def test_hand_computed_rates():
    # 4 items:
    # Item 1: label=False, verdict=1 (false pass)
    # Item 2: label=False, verdict=0 (true fail)
    # Item 3: label=True,  verdict=1 (true pass)
    # Item 4: label=True,  verdict=0 (false fail)
    labels = [False, False, True, True]
    verdicts = [1, 0, 1, 0]

    fp, ff, ba = compute_rates(verdicts, labels)
    assert fp == 0.5
    assert ff == 0.5
    assert ba == 0.5

    kappa = cohen_kappa([1 if l else 0 for l in labels], verdicts)
    # po = 2/4 = 0.5, pe = 0.5*0.5 + 0.5*0.5 = 0.5, kappa = 0
    assert kappa == 0.0


def test_unanimity_and_confident_wrong():
    # Item A repeats: [1, 1, 1], label=0 -> unanimous=True, wrong=True -> confident_wrong=True
    # Item B repeats: [1, 0, 1], label=1 -> unanimous=False, majority=1 (correct)
    # Item C repeats: [0, 0, 0], label=0 -> unanimous=True, wrong=False -> confident_wrong=False
    cells = [
        {"repeats": [1, 1, 1], "label": 0},
        {"repeats": [1, 0, 1], "label": 1},
        {"repeats": [0, 0, 0], "label": 0},
    ]

    unanimous_count = sum(1 for c in cells if len(set(c["repeats"])) == 1)
    unanimity_rate = unanimous_count / len(cells)
    assert round(unanimity_rate, 4) == round(2 / 3, 4)

    confident_wrong_count = sum(
        1 for c in cells if len(set(c["repeats"])) == 1 and c["repeats"][0] != c["label"]
    )
    confident_wrong_rate = confident_wrong_count / len(cells)
    assert round(confident_wrong_rate, 4) == round(1 / 3, 4)
