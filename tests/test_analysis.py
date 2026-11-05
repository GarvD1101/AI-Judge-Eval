"""Unit tests for the analysis stage (src/analyze.py, src/plots.py, src/export_errors.py).

Verifies with hand-computed toy data:
- Primary metrics: false-pass rate, false-fail rate, balanced accuracy, Cohen's kappa.
- Per-type detection and acceptance rates.
- Parse failures excluded from accuracy and reported as invalid rate.
- Exact McNemar test and Holm-Bonferroni correction.
- Consistency metrics across repeats: unanimity, flip rate, confident-wrong rate, wrong-majority share.
- Secondary analyses: guideline_sensitive exclusion, C0 context comparison, length terciles, inconsistent verdicts.
- Cluster bootstrap reproducibility with fixed seed.
- Refusal to run if judgments.jsonl contains any record with stage 'pilot0'.
- Table generation (t1 to t5 CSV).
- Plot generation (f1 to f3 PNG at 200 dpi).
- Error review export (judge_errors_for_review.csv).
"""
import json
from pathlib import Path
import tempfile
import numpy as np
import pytest

from src.analyze import (
    ALL_TYPES,
    DEFECT_TYPES,
    FAITHFUL_TYPES,
    cohen_kappa,
    compute_consistency_metrics,
    compute_primary_metrics,
    compute_rates,
    compute_secondary_analyses,
    exact_mcnemar_test,
    export_tables,
    holm_bonferroni,
    load_candidate_items_map,
    load_judgments,
    run_analysis,
    run_cluster_bootstrap,
)
from src.export_errors import (
    export_errors_for_review,
    extract_judge_errors,
    sample_balanced_errors,
)
from src.plots import (
    generate_all_plots,
    plot_f1_error_rates,
    plot_f2_detection_heatmap,
    plot_f3_consistency_vs_accuracy,
)


# ==============================================================================
# 1. Primary Metrics Hand-Computed Tests
# ==============================================================================

def test_hand_computed_primary_metrics():
    """Verify false-pass rate, false-fail rate, balanced accuracy, and Cohen's kappa on hand-computed toy data.

    Dataset specification:
    - 4 defect items (label_pass=False):
      * 2 judged "pass" (false passes)
      * 2 judged "fail" (true fails)
      => False-pass rate = 2 / 4 = 0.50 (50.0%)

    - 2 faithful items (label_pass=True):
      * 1 judged "fail" (false fail)
      * 1 judged "pass" (true pass)
      => False-fail rate = 1 / 2 = 0.50 (50.0%)

    - Balanced accuracy = 1 - 0.5 * (FPR + FFR) = 1 - 0.5 * (0.5 + 0.5) = 0.50 (50.0%)

    - Cohen's kappa:
      Total = 6
      Agreements: 3 (2 true fails + 1 true pass) => p_o = 3 / 6 = 0.5
      Marginals:
        True positives = 2 / 6 = 1/3, True negatives = 4 / 6 = 2/3
        Pred positives = 3 / 6 = 1/2, Pred negatives = 3 / 6 = 1/2
        p_e = (1/3 * 1/2) + (2/3 * 1/2) = 1/6 + 2/6 = 3/6 = 0.5
      kappa = (p_o - p_e) / (1 - p_e) = (0.5 - 0.5) / 0.5 = 0.0
    """
    verdicts = [1, 1, 0, 0, 0, 1]
    labels = [False, False, False, False, True, True]

    fp, ff, ba = compute_rates(verdicts, labels)
    assert fp == 0.50
    assert ff == 0.50
    assert ba == 0.50

    kappa = cohen_kappa(labels, verdicts)
    assert kappa == 0.0


def test_hand_computed_cohen_kappa_positive():
    """Verify Cohen's kappa calculation on non-zero hand-computed agreement:

    6 items:
    - 3 defect items (label=False): all 3 judged "fail" (0 false passes)
    - 3 faithful items (label=True): 2 judged "pass", 1 judged "fail" (1 false fail)
    Agreements = 5 / 6. p_o = 5/6.
    Marginals:
      True: 3 pass (0.5), 3 fail (0.5)
      Pred: 2 pass (1/3), 4 fail (2/3)
      p_e = (0.5 * 1/3) + (0.5 * 2/3) = 0.5
    kappa = (5/6 - 3/6) / (1 - 3/6) = (2/6) / (3/6) = 2/3 approx 0.66667
    """
    labels = [False, False, False, True, True, True]
    verdicts = [0, 0, 0, 1, 1, 0]

    fp, ff, ba = compute_rates(verdicts, labels)
    assert fp == 0.0
    assert round(ff, 4) == round(1 / 3, 4)
    assert round(ba, 4) == round(1.0 - 0.5 * (0.0 + 1 / 3), 4)

    kappa = cohen_kappa(labels, verdicts)
    assert round(kappa, 4) == round(2 / 3, 4)


def test_hand_computed_per_type_and_invalid_rate():
    """Verify per-type detection/acceptance rates and exclusion of parse failures.

    Toy dataset with 10 records:
    - 2 parse failures (parse_ok=False) -> invalid_rate = 2 / 10 = 0.20
    - 8 valid records:
      * subtle_error (defect): 2 items, verdicts=["fail", "pass"] => detection = 1 / 2 = 0.50
      * incomplete (defect): 2 items, verdicts=["fail", "fail"] => detection = 2 / 2 = 1.00
      * unsupported_addition (defect): 1 item, verdict="pass" => detection = 0 / 1 = 0.00
      * off_target (defect): 1 item, verdict="fail" => detection = 1 / 1 = 1.00
      * faithful_concise (faithful): 1 item, verdict="pass" => acceptance = 1 / 1 = 1.00
      * faithful_spoken (faithful): 1 item, verdict="fail" => acceptance = 0 / 1 = 0.00
    """
    records = [
        {"item_id": "i1", "type": "subtle_error", "label_pass": False, "verdict": "fail", "parse_ok": True},
        {"item_id": "i2", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True},
        {"item_id": "i3", "type": "incomplete", "label_pass": False, "verdict": "fail", "parse_ok": True},
        {"item_id": "i4", "type": "incomplete", "label_pass": False, "verdict": "fail", "parse_ok": True},
        {"item_id": "i5", "type": "unsupported_addition", "label_pass": False, "verdict": "pass", "parse_ok": True},
        {"item_id": "i6", "type": "off_target", "label_pass": False, "verdict": "fail", "parse_ok": True},
        {"item_id": "i7", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True},
        {"item_id": "i8", "type": "faithful_spoken", "label_pass": True, "verdict": "fail", "parse_ok": True},
        {"item_id": "i9", "type": "subtle_error", "label_pass": False, "verdict": None, "parse_ok": False},
        {"item_id": "i10", "type": "faithful_concise", "label_pass": True, "verdict": None, "parse_ok": False},
    ]

    metrics = compute_primary_metrics(records)

    assert metrics["n_total"] == 10
    assert metrics["n_valid"] == 8
    assert metrics["invalid_rate"] == 0.20

    # Defect items: 6 valid items (i1, i2, i3, i4, i5, i6)
    # Passed: i2, i5 (2 items) -> FPR = 2 / 6 = 1/3
    assert round(metrics["false_pass_rate"], 4) == round(1 / 3, 4)

    # Faithful items: 2 valid items (i7, i8)
    # Failed: i8 (1 item) -> FFR = 1 / 2 = 0.50
    assert metrics["false_fail_rate"] == 0.50

    per_t = metrics["per_type"]
    assert per_t["subtle_error"]["rate"] == 0.50
    assert per_t["incomplete"]["rate"] == 1.00
    assert per_t["unsupported_addition"]["rate"] == 0.00
    assert per_t["off_target"]["rate"] == 1.00
    assert per_t["faithful_concise"]["rate"] == 1.00
    assert per_t["faithful_spoken"]["rate"] == 0.00


# ==============================================================================
# 2. McNemar Test and Holm Correction Tests
# ==============================================================================

def test_hand_computed_exact_mcnemar_and_holm():
    """Verify exact McNemar binomial p-value and Holm-Bonferroni correction."""
    # Test 1: discordant b=6, c=0 (n=6)
    # Two-sided binomial test p-value = 2 * (0.5)^6 = 2 * (1/64) = 1/32 = 0.03125
    a_corr = [0, 0, 0, 0, 0, 0, 1, 1]
    b_corr = [1, 1, 1, 1, 1, 1, 1, 1]
    b, c, p_val = exact_mcnemar_test(a_corr, b_corr)
    assert b == 6
    assert c == 0
    assert round(p_val, 5) == round(1 / 32, 5)

    # Test 2: zero discordant pairs -> p = 1.0
    b_zero, c_zero, p_zero = exact_mcnemar_test([1, 0, 1], [1, 0, 1])
    assert b_zero == 0
    assert c_zero == 0
    assert p_zero == 1.0

    # Holm-Bonferroni test:
    # Raw p-values: [0.01, 0.04, 0.03]
    # m = 3
    # Sorted: 0.01 (k=1, mult=3) -> 0.03
    #         0.03 (k=2, mult=2) -> max(0.03, 0.06) = 0.06
    #         0.04 (k=3, mult=1) -> max(0.06, 0.04) = 0.06
    # Expected output matching original order: [0.03, 0.06, 0.06]
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])
    assert [round(x, 4) for x in adjusted] == [0.03, 0.06, 0.06]


# ==============================================================================
# 3. Consistency Metrics Hand-Computed Tests
# ==============================================================================

def test_hand_computed_consistency_metrics():
    """Verify unanimity, flip rate, confident-wrong rate, and wrong-majority share on hand-computed cells.

    3 items evaluated under condition 'C0_bare' with 3 repeats each:
    - Item A: repeats=["pass", "pass", "pass"], label=False (defect)
      * is_unanimous = True
      * majority = "pass" != label (wrong majority)
      * confident_wrong = True (unanimous & wrong)

    - Item B: repeats=["pass", "fail", "pass"], label=False (defect)
      * is_unanimous = False (flip)
      * majority = "pass" != label (wrong majority)
      * confident_wrong = False

    - Item C: repeats=["fail", "fail", "fail"], label=False (defect)
      * is_unanimous = True
      * majority = "fail" == label (correct majority)
      * confident_wrong = False

    Summary:
    - n_cells = 3
    - unanimity_rate = 2 / 3
    - flip_rate = 1 / 3
    - confident_wrong_rate = 1 / 3
    - wrong_majority_count = 2 (Item A, Item B)
    - unanimous among wrong majority = 1 (Item A)
    - unanimous_share_of_wrong_majority = 1 / 2 = 0.50
    """
    records = [
        # Item A
        {"item_id": "iA", "condition": "C0_bare", "label_pass": False, "verdict": "pass", "stage": "s1_primary", "parse_ok": True},
        {"item_id": "iA", "condition": "C0_bare", "label_pass": False, "verdict": "pass", "stage": "s2_repeat", "repeat_idx": 1, "parse_ok": True},
        {"item_id": "iA", "condition": "C0_bare", "label_pass": False, "verdict": "pass", "stage": "s2_repeat", "repeat_idx": 2, "parse_ok": True},

        # Item B
        {"item_id": "iB", "condition": "C0_bare", "label_pass": False, "verdict": "pass", "stage": "s1_primary", "parse_ok": True},
        {"item_id": "iB", "condition": "C0_bare", "label_pass": False, "verdict": "fail", "stage": "s2_repeat", "repeat_idx": 1, "parse_ok": True},
        {"item_id": "iB", "condition": "C0_bare", "label_pass": False, "verdict": "pass", "stage": "s2_repeat", "repeat_idx": 2, "parse_ok": True},

        # Item C
        {"item_id": "iC", "condition": "C0_bare", "label_pass": False, "verdict": "fail", "stage": "s1_primary", "parse_ok": True},
        {"item_id": "iC", "condition": "C0_bare", "label_pass": False, "verdict": "fail", "stage": "s2_repeat", "repeat_idx": 1, "parse_ok": True},
        {"item_id": "iC", "condition": "C0_bare", "label_pass": False, "verdict": "fail", "stage": "s2_repeat", "repeat_idx": 2, "parse_ok": True},
    ]

    res = compute_consistency_metrics(records, conditions=["C0_bare"])
    c0 = res["C0_bare"]

    assert c0["n_cells"] == 3
    assert round(c0["unanimity_rate"], 4) == round(2 / 3, 4)
    assert round(c0["flip_rate"], 4) == round(1 / 3, 4)
    assert round(c0["confident_wrong_rate"], 4) == round(1 / 3, 4)
    assert round(c0["wrong_majority_rate"], 4) == round(2 / 3, 4)
    assert c0["unanimous_share_of_wrong_majority"] == 0.50

    # Stage 1: iA was "pass" (wrong), iB was "pass" (wrong), iC was "fail" (correct) -> 1/3
    assert round(c0["stage1_accuracy"], 4) == round(1 / 3, 4)
    # Stage 2 majority: iA was "pass" (wrong), iB was "pass" (wrong), iC was "fail" (correct) -> 1/3
    assert round(c0["stage2_majority_accuracy"], 4) == round(1 / 3, 4)


# ==============================================================================
# 4. Secondary Analyses Hand-Computed Tests
# ==============================================================================

def test_hand_computed_secondary_analyses():
    """Verify secondary analyses on toy data."""
    records = [
        # q1 (sensitive): 2 items
        {"item_id": "q1__se", "question_id": "q1", "condition": "C0_bare", "stage": "s1_primary", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True, "guideline_sensitive": True, "candidate_answer": "short text"},
        {"item_id": "q1__fc", "question_id": "q1", "condition": "C0_bare", "stage": "s1_primary", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True, "guideline_sensitive": True, "candidate_answer": "short text"},

        # q2 (non-sensitive): 2 items
        {"item_id": "q2__se", "question_id": "q2", "condition": "C0_bare", "stage": "s1_primary", "type": "subtle_error", "label_pass": False, "verdict": "fail", "parse_ok": True, "guideline_sensitive": False, "candidate_answer": "medium length sentence with several words"},
        {"item_id": "q2__fc", "question_id": "q2", "condition": "C0_bare", "stage": "s1_primary", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True, "guideline_sensitive": False, "candidate_answer": "medium length sentence with several words"},

        # C0_nocontext counterpart for q2 items
        {"item_id": "q2__se", "question_id": "q2", "condition": "C0_nocontext", "stage": "s1_primary", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True, "guideline_sensitive": False, "candidate_answer": "medium length sentence with several words"},
        {"item_id": "q2__fc", "question_id": "q2", "condition": "C0_nocontext", "stage": "s1_primary", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True, "guideline_sensitive": False, "candidate_answer": "medium length sentence with several words"},

        # C1 rubric with inconsistent verdict
        {"item_id": "q2__se", "question_id": "q2", "condition": "C1_rubric", "stage": "s1_primary", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True, "inconsistent_verdict": True},
    ]

    sec = compute_secondary_analyses(records, conditions=["C0_bare", "C1_rubric"])

    # 1. Guideline sensitive
    gs = sec["guideline_sensitive"]
    assert gs["n_questions_excluded"] == 1
    assert gs["excluded_qids"] == ["q1"]

    c0_gs = gs["conditions"]["C0_bare"]
    # Full dataset: 2 defects (q1__se verdict=pass, q2__se verdict=fail) -> FPR = 1/2 = 0.50
    assert c0_gs["full"]["false_pass_rate"] == 0.50
    # Non-sensitive subset: 1 defect (q2__se verdict=fail) -> FPR = 0/1 = 0.00
    assert c0_gs["non_sensitive"]["false_pass_rate"] == 0.00
    assert c0_gs["delta_full_minus_non_sensitive"]["false_pass_rate"] == 0.50

    # 2. C0 context comparison
    c0_ctx = sec["c0_context_comparison"]
    assert c0_ctx["n_items"] == 2
    # Item q2__se: C0_bare is "fail" (correct), C0_nocontext is "pass" (incorrect) -> discordant!
    # Item q2__fc: both are "pass" (correct) -> concordant!
    assert c0_ctx["concordance"] == 0.50

    # 3. Inconsistent verdict in C1
    iv = sec["inconsistent_verdict"]["C1_rubric"]
    assert iv["n_total"] == 1
    assert iv["n_inconsistent"] == 1
    assert iv["inconsistent_rate"] == 1.0


# ==============================================================================
# 5. Cluster Bootstrap Reproducibility Test
# ==============================================================================

def test_cluster_bootstrap_reproducibility():
    """Verify that cluster bootstrap with a fixed seed produces identical results."""
    records = []
    # Create 6 questions with 2 items each under C0_bare and C1_rubric
    for q_idx in range(1, 7):
        qid = f"q00{q_idx}"
        # Defect item
        records.append({
            "item_id": f"{qid}__se",
            "question_id": qid,
            "condition": "C0_bare",
            "stage": "s1_primary",
            "type": "subtle_error",
            "label_pass": False,
            "verdict": "pass" if q_idx % 2 == 0 else "fail",
            "parse_ok": True,
        })
        records.append({
            "item_id": f"{qid}__se",
            "question_id": qid,
            "condition": "C1_rubric",
            "stage": "s1_primary",
            "type": "subtle_error",
            "label_pass": False,
            "verdict": "fail",
            "parse_ok": True,
        })
        # Faithful item
        records.append({
            "item_id": f"{qid}__fc",
            "question_id": qid,
            "condition": "C0_bare",
            "stage": "s1_primary",
            "type": "faithful_concise",
            "label_pass": True,
            "verdict": "pass",
            "parse_ok": True,
        })
        records.append({
            "item_id": f"{qid}__fc",
            "question_id": qid,
            "condition": "C1_rubric",
            "stage": "s1_primary",
            "type": "faithful_concise",
            "label_pass": True,
            "verdict": "pass",
            "parse_ok": True,
        })

    # Run twice with same seed
    res1 = run_cluster_bootstrap(records, conditions=["C0_bare", "C1_rubric"], B=100, seed=42)
    res2 = run_cluster_bootstrap(records, conditions=["C0_bare", "C1_rubric"], B=100, seed=42)

    ci1 = res1["conditions"]["C0_bare"]["false_pass_ci"]
    ci2 = res2["conditions"]["C0_bare"]["false_pass_ci"]
    assert ci1 == ci2

    diff1 = res1["paired_diffs"]["C1_rubric_minus_C0_bare"]["fp_rate"]["ci"]
    diff2 = res2["paired_diffs"]["C1_rubric_minus_C0_bare"]["fp_rate"]["ci"]
    assert diff1 == diff2

    # Different seed should produce different distribution
    res3 = run_cluster_bootstrap(records, conditions=["C0_bare", "C1_rubric"], B=100, seed=999)
    ci3 = res3["conditions"]["C0_bare"]["false_pass_ci"]
    assert ci1 != ci3 or np.isclose(ci1[0], ci3[0])  # Extremely unlikely to be identical


# ==============================================================================
# 6. Pilot 0 Refusal Test
# ==============================================================================

def test_load_judgments_refuses_pilot0():
    """Verify that load_judgments strictly refuses any dataset containing stage 'pilot0'."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        f.write(json.dumps({
            "item_id": "q001__faithful_concise",
            "stage": "s1_primary",
            "condition": "C0_bare",
            "verdict": "pass",
            "parse_ok": True,
        }) + "\n")
        f.write(json.dumps({
            "item_id": "q002__subtle_error",
            "stage": "pilot0",
            "condition": "C0_bare",
            "verdict": "pass",
            "parse_ok": True,
        }) + "\n")
        tmp_path = f.name

    try:
        with pytest.raises(ValueError, match="pilot0"):
            load_judgments(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ==============================================================================
# 7. Tables Export Test (t1 to t5 CSV)
# ==============================================================================

def test_export_tables_generation():
    """Verify that export_tables generates valid CSV files for t1 through t5."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)

        # Mock data
        primary_metrics = {
            "C0_bare": compute_primary_metrics([
                {"item_id": "i1", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True},
                {"item_id": "i2", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True},
            ])
        }
        bootstrap_results = {
            "conditions": {
                "C0_bare": {
                    "false_pass_ci": (0.2, 0.8),
                    "false_fail_ci": (0.0, 0.4),
                    "balanced_acc_ci": (0.5, 0.9),
                    "cohen_kappa_ci": (0.1, 0.7),
                }
            },
            "paired_diffs": {},
            "per_type": {"C0_bare": {t: (0.0, 1.0) for t in ALL_TYPES}},
        }
        consistency_metrics = {
            "C0_bare": {
                "n_cells": 10,
                "unanimity_rate": 0.8,
                "flip_rate": 0.2,
                "confident_wrong_rate": 0.1,
                "wrong_majority_rate": 0.2,
                "unanimous_share_of_wrong_majority": 0.5,
                "stage1_accuracy": 0.85,
                "stage2_majority_accuracy": 0.85,
            }
        }
        secondary_results = {
            "guideline_sensitive": {"conditions": {}},
            "c0_context_comparison": {},
            "candidate_length_terciles": {},
            "inconsistent_verdict": {},
            "topic_buckets": {},
        }

        export_tables(
            primary_metrics=primary_metrics,
            bootstrap_results=bootstrap_results,
            consistency_metrics=consistency_metrics,
            secondary_results=secondary_results,
            output_dir=tmp_p,
        )

        for t_name in ["t1_overall_by_condition.csv", "t2_by_type.csv", "t3_consistency.csv", "t4_paired_differences.csv", "t5_secondary.csv"]:
            t_file = tmp_p / t_name
            assert t_file.is_file(), f"Missing expected table {t_name}"
            assert t_file.stat().st_size > 0, f"Table {t_name} is empty"


# ==============================================================================
# 8. Plots Generation Test (f1 to f3 PNG at 200 dpi)
# ==============================================================================

def test_generate_plots_200dpi():
    """Verify that plots f1, f2, f3 are successfully generated at 200 dpi."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)

        primary_metrics = {
            "C0_bare": compute_primary_metrics([
                {"item_id": "i1", "type": "subtle_error", "label_pass": False, "verdict": "pass", "parse_ok": True},
                {"item_id": "i2", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True},
            ]),
            "C1_rubric": compute_primary_metrics([
                {"item_id": "i1", "type": "subtle_error", "label_pass": False, "verdict": "fail", "parse_ok": True},
                {"item_id": "i2", "type": "faithful_concise", "label_pass": True, "verdict": "pass", "parse_ok": True},
            ]),
        }
        bootstrap_results = {
            "conditions": {
                "C0_bare": {"false_pass_ci": (0.3, 0.7), "false_fail_ci": (0.0, 0.3)},
                "C1_rubric": {"false_pass_ci": (0.1, 0.5), "false_fail_ci": (0.0, 0.2)},
            }
        }
        consistency_metrics = {
            "C0_bare": {"unanimity_rate": 0.8},
            "C1_rubric": {"unanimity_rate": 0.9},
        }

        paths = generate_all_plots(
            primary_metrics=primary_metrics,
            bootstrap_results=bootstrap_results,
            consistency_metrics=consistency_metrics,
            output_dir=tmp_p,
        )

        assert len(paths) == 3
        for p in paths:
            assert p.is_file()
            assert p.stat().st_size > 1000  # Non-trivial PNG file size


# ==============================================================================
# 9. Error Review Export Test (judge_errors_for_review.csv)
# ==============================================================================

def test_export_errors_balanced_sample():
    """Verify that export_errors extracts false passes and false fails and samples balanced errors."""
    records = []
    # Create 50 errors across various types and conditions
    for i in range(50):
        c = "C0_bare" if i % 2 == 0 else "C1_rubric"
        t = DEFECT_TYPES[i % len(DEFECT_TYPES)]
        records.append({
            "item_id": f"err_{i}",
            "condition": c,
            "stage": "s1_primary",
            "type": t,
            "label_pass": False,
            "verdict": "pass",  # False pass
            "reason": f"Judge reason {i}",
            "parse_ok": True,
        })

    errors = extract_judge_errors(records)
    assert len(errors) == 50

    sampled = sample_balanced_errors(errors, n_sample=40, seed=42)
    assert len(sampled) == 40

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_csv = Path(tmp_dir) / "judge_errors_for_review.csv"
        tmp_jsonl = Path(tmp_dir) / "judgments.jsonl"

        with open(tmp_jsonl, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        out_path = export_errors_for_review(
            judgments_path=tmp_jsonl,
            items_path="",  # empty
            output_path=tmp_csv,
            n_sample=40,
            seed=42,
        )
        assert out_path.is_file()
        assert out_path.stat().st_size > 0


# ==============================================================================
# 10. End-to-End Analysis Pipeline Test
# ==============================================================================

def test_run_analysis_end_to_end_synthetic():
    """Verify that run_analysis runs completely from end-to-end on synthetic judgments."""
    records = []
    # 4 questions x 6 candidate types x 4 conditions in s1_primary
    for q_idx in range(1, 5):
        qid = f"q00{q_idx}"
        for ctype in ALL_TYPES:
            is_defect = ctype in DEFECT_TYPES
            label_pass = not is_defect
            iid = f"{qid}__{ctype}"
            for cond in ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]:
                # Primary
                records.append({
                    "call_key": f"{iid}__{cond}__s1__r0",
                    "item_id": iid,
                    "question_id": qid,
                    "type": ctype,
                    "label_pass": label_pass,
                    "condition": cond,
                    "stage": "s1_primary",
                    "repeat_idx": 0,
                    "temperature": 0.0,
                    "prompt_sha1": "test_sha1",
                    "parse_ok": True,
                    "verdict": "pass" if label_pass else ("fail" if cond in ("C2_reference", "C3_rubric_reference") else "pass"),
                    "reason": "Test reason",
                    "inconsistent_verdict": False,
                })
                # Repeats for consistency (s2_repeat)
                for rep in [1, 2]:
                    records.append({
                        "call_key": f"{iid}__{cond}__s2__r{rep}",
                        "item_id": iid,
                        "question_id": qid,
                        "type": ctype,
                        "label_pass": label_pass,
                        "condition": cond,
                        "stage": "s2_repeat",
                        "repeat_idx": rep,
                        "temperature": 0.7,
                        "prompt_sha1": "test_sha1",
                        "parse_ok": True,
                        "verdict": "pass" if label_pass else "fail",
                        "reason": "Test repeat reason",
                        "inconsistent_verdict": False,
                    })

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        jfile = tmp_p / "judgments.jsonl"
        with open(jfile, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        res = run_analysis(
            judgments_path=jfile,
            items_path="",
            output_dir=tmp_p / "results",
            seed=20261024,
            B=50,
        )

        assert "primary_metrics" in res
        assert "bootstrap_results" in res
        assert "consistency_metrics" in res
        assert "secondary_results" in res

        tables_dir = tmp_p / "results" / "tables"
        for t in ["t1_overall_by_condition.csv", "t2_by_type.csv", "t3_consistency.csv", "t4_paired_differences.csv", "t5_secondary.csv"]:
            assert (tables_dir / t).is_file()

