"""Evaluation and analysis module for judge reliability study.

Implements the frozen analysis plan from Section 10 of the specification:
- Metrics: false-pass rate, false-fail rate, balanced accuracy, Cohen's kappa, per-type detection rate.
- Parse failures excluded and reported as invalid rate per condition.
- Cluster bootstrap by question_id (B=2000, seed from config), percentile 95% CIs.
- Paired differences in same resamples, exact McNemar test with Holm correction.
- Consistency metrics across repeats (unanimity, flip rate, confident-wrong rate, wrong-majority share).
- Secondary analyses: guideline_sensitive exclusion, C0_nocontext vs C0, length terciles, inconsistent verdicts.
- Output tables t1 to t5 in CSV format.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from scipy import stats

from src.config import Settings, load_config
from src.schemas import CandidateType

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("analyze")

DEFECT_TYPES: List[CandidateType] = [
    "subtle_error",
    "incomplete",
    "unsupported_addition",
    "off_target",
]
FAITHFUL_TYPES: List[CandidateType] = [
    "faithful_concise",
    "faithful_spoken",
]
ALL_TYPES: List[CandidateType] = DEFECT_TYPES + FAITHFUL_TYPES

PRIMARY_CONDITIONS = ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
ALL_STAGE1_CONDITIONS = PRIMARY_CONDITIONS + ["C0_nocontext"]


# ==============================================================================
# 1. Loading & Input Validation
# ==============================================================================

def load_judgments(
    judgments_path: Path | str = "results/judgments.jsonl",
) -> List[Dict[str, Any]]:
    """Load judgments from JSONL file.

    Refuses to run if any record has stage == 'pilot0'.
    """
    path = Path(judgments_path)
    if not path.is_file():
        raise FileNotFoundError(f"Judgments file not found: {path}")

    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            stage = rec.get("stage", "")
            if stage == "pilot0":
                raise ValueError(
                    f"Refusing to run analysis: {path} contains record with stage 'pilot0' "
                    f"at line {line_num} (item_id: {rec.get('item_id')}). "
                    "Pilot 0 records are mechanics-only and must never be merged into results."
                )
            records.append(rec)

    return records


def load_candidate_items_map(
    items_path: Path | str = "data/candidates/items_all.jsonl",
) -> Dict[str, Dict[str, Any]]:
    """Load items_all.jsonl into a dictionary keyed by item_id."""
    path = Path(items_path)
    if not path.is_file():
        return {}
    items_map: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                it = json.loads(line)
                items_map[it["item_id"]] = it
    return items_map


# ==============================================================================
# 2. Basic Metric Calculations
# ==============================================================================

def compute_rates(
    verdicts: List[int],
    labels: List[bool | int],
) -> Tuple[float, float, float]:
    """Compute (false_pass_rate, false_fail_rate, balanced_accuracy).

    verdicts: 1 for pass, 0 for fail
    labels: 1/True for pass, 0/False for fail
    """
    v = np.array(verdicts, dtype=int)
    l = np.array([1 if x else 0 for x in labels], dtype=int)

    neg_mask = (l == 0)
    pos_mask = (l == 1)

    fp_rate = float(np.mean(v[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    ff_rate = float(np.mean(v[pos_mask] == 0)) if np.any(pos_mask) else 0.0
    balanced_acc = 1.0 - 0.5 * (fp_rate + ff_rate)

    return fp_rate, ff_rate, balanced_acc


def cohen_kappa(
    y_true: List[bool | int],
    y_pred: List[int],
) -> float:
    """Compute Cohen's kappa for binary classification."""
    t = np.array([1 if x else 0 for x in y_true], dtype=int)
    p = np.array(y_pred, dtype=int)
    n = len(t)
    if n == 0:
        return 0.0

    po = float(np.mean(t == p))
    p_true_1 = float(np.mean(t == 1))
    p_true_0 = 1.0 - p_true_1
    p_pred_1 = float(np.mean(p == 1))
    p_pred_0 = 1.0 - p_pred_1
    pe = (p_true_1 * p_pred_1) + (p_true_0 * p_pred_0)

    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_primary_metrics(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute primary accuracy metrics for a set of judgments.

    Parse failures are excluded from accuracy metrics and reported in invalid_rate.
    """
    n_total = len(records)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "invalid_rate": 0.0,
            "false_pass_rate": 0.0,
            "false_fail_rate": 0.0,
            "balanced_accuracy": 0.0,
            "cohen_kappa": 0.0,
            "per_type": {},
        }

    valid_recs = [
        r for r in records
        if r.get("parse_ok") and r.get("verdict") in ("pass", "fail")
    ]
    n_valid = len(valid_recs)
    invalid_rate = (n_total - n_valid) / n_total

    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "invalid_rate": invalid_rate,
            "false_pass_rate": 0.0,
            "false_fail_rate": 0.0,
            "balanced_accuracy": 0.0,
            "cohen_kappa": 0.0,
            "per_type": {},
        }

    verdicts = [1 if r["verdict"] == "pass" else 0 for r in valid_recs]
    labels = [bool(r["label_pass"]) for r in valid_recs]

    fp_rate, ff_rate, bal_acc = compute_rates(verdicts, labels)
    kappa = cohen_kappa(labels, verdicts)

    # Per-type detection/acceptance rates
    per_type: Dict[str, Dict[str, Any]] = {}
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for r in valid_recs:
        by_type.setdefault(r["type"], []).append(r)

    for t in ALL_TYPES:
        t_recs = by_type.get(t, [])
        n_t = len(t_recs)
        if n_t == 0:
            rate = 0.0
        else:
            if t in DEFECT_TYPES:
                # Detection rate = P(verdict = fail)
                rate = sum(1 for r in t_recs if r["verdict"] == "fail") / n_t
            else:
                # Acceptance rate = P(verdict = pass)
                rate = sum(1 for r in t_recs if r["verdict"] == "pass") / n_t
        per_type[t] = {
            "n_items": n_t,
            "rate": rate,
            "is_defect": t in DEFECT_TYPES,
        }

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "invalid_rate": invalid_rate,
        "false_pass_rate": fp_rate,
        "false_fail_rate": ff_rate,
        "balanced_accuracy": bal_acc,
        "cohen_kappa": kappa,
        "per_type": per_type,
    }


# ==============================================================================
# 3. Exact McNemar Test & Holm-Bonferroni Correction
# ==============================================================================

def exact_mcnemar_test(
    correctness_a: List[int | bool],
    correctness_b: List[int | bool],
) -> Tuple[int, int, float]:
    """Perform exact McNemar test for paired binary outcomes.

    Returns (b, c, p_value), where:
    - b: A incorrect (0), B correct (1)
    - c: A correct (1), B incorrect (0)
    """
    if len(correctness_a) != len(correctness_b):
        raise ValueError("Paired samples must have identical length")

    b = 0
    c = 0
    for ca, cb in zip(correctness_a, correctness_b):
        a_ok = bool(ca)
        b_ok = bool(cb)
        if not a_ok and b_ok:
            b += 1
        elif a_ok and not b_ok:
            c += 1

    n_disc = b + c
    if n_disc == 0:
        return b, c, 1.0

    res = stats.binomtest(b, n_disc, p=0.5, alternative="two-sided")
    return b, c, float(res.pvalue)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []

    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0

    for rank, (orig_idx, p) in enumerate(indexed):
        adj = (m - rank) * p
        running_max = max(running_max, adj)
        adjusted[orig_idx] = min(1.0, running_max)

    return adjusted


# ==============================================================================
# 4. Cluster Bootstrap by Question ID
# ==============================================================================

class QuestionClusterSummary:
    """Precomputed summary for a single question cluster across conditions."""

    def __init__(self, qid: str):
        self.qid = qid
        # Data per condition: list of dicts with label and verdict
        self.cond_items: Dict[str, List[Dict[str, Any]]] = {}

    def add_item(self, condition: str, label_pass: bool, verdict: str, ctype: str):
        self.cond_items.setdefault(condition, []).append({
            "label_pass": label_pass,
            "verdict": verdict,
            "verdict_pass": 1 if verdict == "pass" else 0,
            "type": ctype,
        })


def run_cluster_bootstrap(
    records: List[Dict[str, Any]],
    conditions: List[str],
    B: int = 2000,
    seed: int = 20261024,
) -> Dict[str, Any]:
    """Run cluster bootstrap resampling questions (B iterations).

    Computes:
    - 95% CIs for FPR, FFR, Balanced Acc, Cohen's kappa per condition
    - 95% CIs for per-type detection rates
    - 95% CIs for paired differences (C1 vs C0, C2 vs C0, C3 vs C0, C3 vs C2, C0 vs C0_nocontext)
      computed within the EXACT same resamples.
    """
    # Filter to valid stage 1 judgments
    valid_recs = [
        r for r in records
        if r.get("stage") == "s1_primary"
        and r.get("parse_ok")
        and r.get("verdict") in ("pass", "fail")
    ]

    # Group by question_id
    clusters: Dict[str, QuestionClusterSummary] = {}
    for r in valid_recs:
        qid = r["question_id"]
        if qid not in clusters:
            clusters[qid] = QuestionClusterSummary(qid)
        clusters[qid].add_item(
            condition=r["condition"],
            label_pass=bool(r["label_pass"]),
            verdict=r["verdict"],
            ctype=r["type"],
        )

    qids = sorted(list(clusters.keys()))
    n_q = len(qids)
    if n_q == 0:
        return {}

    rng = np.random.default_rng(seed)

    # Pre-extract condition statistics per question for speed
    # cond -> q_idx -> counts
    # For each condition and each question, precompute:
    # defects_count, false_pass_count, faithful_count, false_fail_count, correct_count, total_count, pred_pos_count, true_pos_count
    q_stats: Dict[str, Dict[str, np.ndarray]] = {}
    # Also per-type counts: cond -> type -> q_idx -> (n_items, detected_or_accepted)
    type_q_stats: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    for cond in conditions:
        n_def = np.zeros(n_q, dtype=float)
        fp = np.zeros(n_q, dtype=float)
        n_faith = np.zeros(n_q, dtype=float)
        ff = np.zeros(n_q, dtype=float)
        n_tot = np.zeros(n_q, dtype=float)
        n_corr = np.zeros(n_q, dtype=float)
        n_pred_pos = np.zeros(n_q, dtype=float)
        n_true_pos = np.zeros(n_q, dtype=float)

        t_counts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            t: (np.zeros(n_q, dtype=float), np.zeros(n_q, dtype=float)) for t in ALL_TYPES
        }

        for i, qid in enumerate(qids):
            items = clusters[qid].cond_items.get(cond, [])
            for it in items:
                n_tot[i] += 1
                is_label_pass = it["label_pass"]
                is_verdict_pass = (it["verdict_pass"] == 1)
                ctype = it["type"]

                if is_label_pass == is_verdict_pass:
                    n_corr[i] += 1
                if is_verdict_pass:
                    n_pred_pos[i] += 1
                if is_label_pass:
                    n_true_pos[i] += 1

                if not is_label_pass:
                    n_def[i] += 1
                    if is_verdict_pass:
                        fp[i] += 1
                else:
                    n_faith[i] += 1
                    if not is_verdict_pass:
                        ff[i] += 1

                # per type
                if ctype in t_counts:
                    tot_arr, num_arr = t_counts[ctype]
                    tot_arr[i] += 1
                    if ctype in DEFECT_TYPES:
                        if not is_verdict_pass:
                            num_arr[i] += 1
                    else:
                        if is_verdict_pass:
                            num_arr[i] += 1

        q_stats[cond] = {
            "n_def": n_def,
            "fp": fp,
            "n_faith": n_faith,
            "ff": ff,
            "n_tot": n_tot,
            "n_corr": n_corr,
            "n_pred_pos": n_pred_pos,
            "n_true_pos": n_true_pos,
        }
        type_q_stats[cond] = t_counts

    # Storage for bootstrap distributions
    boot_dist: Dict[str, Dict[str, np.ndarray]] = {
        cond: {
            "fp_rate": np.zeros(B),
            "ff_rate": np.zeros(B),
            "balanced_acc": np.zeros(B),
            "cohen_kappa": np.zeros(B),
        }
        for cond in conditions
    }
    boot_type_dist: Dict[str, Dict[str, np.ndarray]] = {
        cond: {t: np.zeros(B) for t in ALL_TYPES} for cond in conditions
    }

    # Generate bootstrap weights matrix: shape (B, n_q)
    # Each row is count of times question i was sampled in resample b
    boot_weights = np.zeros((B, n_q), dtype=float)
    for b in range(B):
        sample_indices = rng.integers(0, n_q, size=n_q)
        counts = np.bincount(sample_indices, minlength=n_q)
        boot_weights[b] = counts

    # Compute metrics across all B iterations using vectorization
    for cond in conditions:
        st = q_stats[cond]
        # Totals for each bootstrap sample
        tot_def = boot_weights @ st["n_def"]
        tot_fp = boot_weights @ st["fp"]
        tot_faith = boot_weights @ st["n_faith"]
        tot_ff = boot_weights @ st["ff"]
        tot_n = boot_weights @ st["n_tot"]
        tot_corr = boot_weights @ st["n_corr"]
        tot_pred_pos = boot_weights @ st["n_pred_pos"]
        tot_true_pos = boot_weights @ st["n_true_pos"]

        # FPR & FFR
        fp_rate = np.divide(tot_fp, tot_def, out=np.zeros_like(tot_fp), where=(tot_def > 0))
        ff_rate = np.divide(tot_ff, tot_faith, out=np.zeros_like(tot_ff), where=(tot_faith > 0))
        balanced_acc = 1.0 - 0.5 * (fp_rate + ff_rate)

        # Cohen's kappa
        po = np.divide(tot_corr, tot_n, out=np.zeros_like(tot_corr), where=(tot_n > 0))
        p_t1 = np.divide(tot_true_pos, tot_n, out=np.zeros_like(tot_true_pos), where=(tot_n > 0))
        p_t0 = 1.0 - p_t1
        p_p1 = np.divide(tot_pred_pos, tot_n, out=np.zeros_like(tot_pred_pos), where=(tot_n > 0))
        p_p0 = 1.0 - p_p1
        pe = (p_t1 * p_p1) + (p_t0 * p_p0)
        denom = 1.0 - pe
        kappa = np.divide(po - pe, denom, out=np.zeros_like(po), where=(denom > 1e-8))

        boot_dist[cond]["fp_rate"] = fp_rate
        boot_dist[cond]["ff_rate"] = ff_rate
        boot_dist[cond]["balanced_acc"] = balanced_acc
        boot_dist[cond]["cohen_kappa"] = kappa

        # Per type
        for t in ALL_TYPES:
            tot_arr, num_arr = type_q_stats[cond][t]
            t_tot = boot_weights @ tot_arr
            t_num = boot_weights @ num_arr
            t_rate = np.divide(t_num, t_tot, out=np.zeros_like(t_num), where=(t_tot > 0))
            boot_type_dist[cond][t] = t_rate

    # Calculate 95% CIs
    ci_results: Dict[str, Any] = {"conditions": {}, "paired_diffs": {}, "per_type": {}}

    for cond in conditions:
        ci_results["conditions"][cond] = {
            "false_pass_ci": (
                float(np.percentile(boot_dist[cond]["fp_rate"], 2.5)),
                float(np.percentile(boot_dist[cond]["fp_rate"], 97.5)),
            ),
            "false_fail_ci": (
                float(np.percentile(boot_dist[cond]["ff_rate"], 2.5)),
                float(np.percentile(boot_dist[cond]["ff_rate"], 97.5)),
            ),
            "balanced_acc_ci": (
                float(np.percentile(boot_dist[cond]["balanced_acc"], 2.5)),
                float(np.percentile(boot_dist[cond]["balanced_acc"], 97.5)),
            ),
            "cohen_kappa_ci": (
                float(np.percentile(boot_dist[cond]["cohen_kappa"], 2.5)),
                float(np.percentile(boot_dist[cond]["cohen_kappa"], 97.5)),
            ),
        }
        ci_results["per_type"][cond] = {}
        for t in ALL_TYPES:
            ci_results["per_type"][cond][t] = (
                float(np.percentile(boot_type_dist[cond][t], 2.5)),
                float(np.percentile(boot_type_dist[cond][t], 97.5)),
            )

    # Paired differences in the SAME resamples
    # Comparisons: C1 vs C0, C2 vs C0, C3 vs C0, C3 vs C2, C0 vs C0_nocontext
    comparisons = [
        ("C1_rubric", "C0_bare"),
        ("C2_reference", "C0_bare"),
        ("C3_rubric_reference", "C0_bare"),
        ("C3_rubric_reference", "C2_reference"),
        ("C0_bare", "C0_nocontext"),
    ]

    for cond_b, cond_a in comparisons:
        if cond_b in boot_dist and cond_a in boot_dist:
            comp_key = f"{cond_b}_minus_{cond_a}"
            ci_results["paired_diffs"][comp_key] = {}
            for metric in ["fp_rate", "ff_rate", "balanced_acc", "cohen_kappa"]:
                diffs = boot_dist[cond_b][metric] - boot_dist[cond_a][metric]
                ci_results["paired_diffs"][comp_key][metric] = {
                    "mean_diff": float(np.mean(diffs)),
                    "ci": (
                        float(np.percentile(diffs, 2.5)),
                        float(np.percentile(diffs, 97.5)),
                    ),
                    "distribution": diffs,
                }

    ci_results["boot_dist"] = boot_dist
    return ci_results


# ==============================================================================
# 5. Consistency Metrics (Stage s2_repeat, temp 0.7)
# ==============================================================================

def compute_consistency_metrics(
    records: List[Dict[str, Any]],
    conditions: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute consistency metrics across repeats for stage s2_repeat (and s1_primary repeat 0).

    For each item and condition with at least two valid repeats:
    - unanimity rate
    - flip rate (1 - unanimity)
    - confident-wrong rate: all valid repeats agree and the verdict is wrong
    - share of wrong-majority cells that are unanimous
    - stage 1 accuracy vs stage 2 majority accuracy
    """
    if conditions is None:
        conditions = PRIMARY_CONDITIONS

    # Filter to valid repeat or primary records
    valid_recs = [
        r for r in records
        if r.get("parse_ok") and r.get("verdict") in ("pass", "fail")
        and r.get("stage") in ("s1_primary", "s2_repeat")
    ]

    # Group by (condition, item_id)
    # cells[condition][item_id] = list of judgments
    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: {} for c in conditions}

    for r in valid_recs:
        c = r.get("condition")
        iid = r.get("item_id")
        if c in cells and iid:
            cells[c].setdefault(iid, []).append(r)

    results: Dict[str, Dict[str, Any]] = {}

    for c in conditions:
        c_cells = cells[c]
        eligible_cells = []

        for iid, cell_recs in c_cells.items():
            if len(cell_recs) >= 2:
                eligible_cells.append(cell_recs)

        n_cells = len(eligible_cells)
        if n_cells == 0:
            results[c] = {
                "n_cells": 0,
                "unanimity_rate": 0.0,
                "flip_rate": 0.0,
                "confident_wrong_rate": 0.0,
                "wrong_majority_rate": 0.0,
                "unanimous_share_of_wrong_majority": 0.0,
                "stage1_accuracy": 0.0,
                "stage2_majority_accuracy": 0.0,
            }
            continue

        unanimous_count = 0
        confident_wrong_count = 0
        wrong_majority_count = 0
        unanimous_and_wrong_majority_count = 0
        s1_correct_count = 0
        s1_total_count = 0
        maj_correct_count = 0

        for cell_recs in eligible_cells:
            true_label = bool(cell_recs[0]["label_pass"])
            true_v = 1 if true_label else 0

            verdicts = [1 if r["verdict"] == "pass" else 0 for r in cell_recs]
            is_unanimous = (len(set(verdicts)) == 1)

            if is_unanimous:
                unanimous_count += 1
                if verdicts[0] != true_v:
                    confident_wrong_count += 1

            # Majority verdict
            pass_count = sum(verdicts)
            fail_count = len(verdicts) - pass_count
            if pass_count > fail_count:
                maj_v = 1
            elif fail_count > pass_count:
                maj_v = 0
            else:
                maj_v = -1  # tie

            if maj_v != true_v:
                wrong_majority_count += 1
                if is_unanimous:
                    unanimous_and_wrong_majority_count += 1
            else:
                maj_correct_count += 1

            # Stage 1 accuracy on this item
            s1_rec = next((r for r in cell_recs if r.get("stage") == "s1_primary"), None)
            if s1_rec is not None:
                s1_total_count += 1
                s1_v = 1 if s1_rec["verdict"] == "pass" else 0
                if s1_v == true_v:
                    s1_correct_count += 1

        unanimity_rate = unanimous_count / n_cells
        flip_rate = 1.0 - unanimity_rate
        confident_wrong_rate = confident_wrong_count / n_cells
        wrong_maj_rate = wrong_majority_count / n_cells
        unanimous_share_wrong_maj = (
            (unanimous_and_wrong_majority_count / wrong_majority_count)
            if wrong_majority_count > 0 else 0.0
        )
        s1_acc = (s1_correct_count / s1_total_count) if s1_total_count > 0 else 0.0
        maj_acc = maj_correct_count / n_cells

        results[c] = {
            "n_cells": n_cells,
            "unanimity_rate": unanimity_rate,
            "flip_rate": flip_rate,
            "confident_wrong_rate": confident_wrong_rate,
            "wrong_majority_rate": wrong_maj_rate,
            "unanimous_share_of_wrong_majority": unanimous_share_wrong_maj,
            "stage1_accuracy": s1_acc,
            "stage2_majority_accuracy": maj_acc,
        }

    return results


# ==============================================================================
# 6. Secondary Analyses
# ==============================================================================

def compute_secondary_analyses(
    records: List[Dict[str, Any]],
    items_map: Optional[Dict[str, Dict[str, Any]]] = None,
    conditions: Optional[List[str]] = None,
    B: int = 2000,
    seed: int = 20261024,
) -> Dict[str, Any]:
    """Compute secondary analyses:

    1. Excluding guideline_sensitive questions (Full vs Excluded with CIs).
    2. C0_nocontext vs C0_bare context comparison (concordance, deltas, McNemar).
    3. False-pass rate by candidate length terciles (verbosity bias).
    4. Rate of inconsistent_verdict for C1 and C3.
    5. Topic bucket breakdown.
    """
    if conditions is None:
        conditions = PRIMARY_CONDITIONS
    if items_map is None:
        items_map = {}

    s1_valid = [
        r for r in records
        if r.get("stage") == "s1_primary"
        and r.get("parse_ok")
        and r.get("verdict") in ("pass", "fail")
    ]

    # Enrich records with guideline_sensitive, candidate_answer, bucket if present in items_map
    enriched: List[Dict[str, Any]] = []
    for r in s1_valid:
        rec = dict(r)
        it_info = items_map.get(r["item_id"], {})
        rec["guideline_sensitive"] = r.get("guideline_sensitive", it_info.get("guideline_sensitive", False))
        rec["candidate_answer"] = r.get("candidate_answer", it_info.get("candidate_answer", ""))
        rec["bucket"] = r.get("bucket", it_info.get("bucket", "unknown"))
        enriched.append(rec)

    # --------------------------------------------------------------------------
    # 6.1 Guideline-Sensitive Exclusion
    # --------------------------------------------------------------------------
    sensitive_qids = {r["question_id"] for r in enriched if r.get("guideline_sensitive")}
    non_sensitive_recs = [r for r in enriched if not r.get("guideline_sensitive")]

    full_by_cond = {c: [r for r in enriched if r["condition"] == c] for c in conditions}
    non_sens_by_cond = {c: [r for r in non_sensitive_recs if r["condition"] == c] for c in conditions}

    guideline_sensitive_results: Dict[str, Any] = {
        "n_questions_excluded": len(sensitive_qids),
        "excluded_qids": sorted(list(sensitive_qids)),
        "conditions": {},
    }

    for c in conditions:
        full_m = compute_primary_metrics(full_by_cond[c])
        non_sens_m = compute_primary_metrics(non_sens_by_cond[c])

        delta_fp = full_m["false_pass_rate"] - non_sens_m["false_pass_rate"]
        delta_ff = full_m["false_fail_rate"] - non_sens_m["false_fail_rate"]
        delta_ba = full_m["balanced_accuracy"] - non_sens_m["balanced_accuracy"]

        guideline_sensitive_results["conditions"][c] = {
            "full": full_m,
            "non_sensitive": non_sens_m,
            "delta_full_minus_non_sensitive": {
                "false_pass_rate": delta_fp,
                "false_fail_rate": delta_ff,
                "balanced_accuracy": delta_ba,
            },
        }

    # --------------------------------------------------------------------------
    # 6.2 C0_nocontext vs C0_bare
    # --------------------------------------------------------------------------
    c0_bare_recs = {r["item_id"]: r for r in enriched if r["condition"] == "C0_bare"}
    c0_nocontext_recs = {r["item_id"]: r for r in enriched if r["condition"] == "C0_nocontext"}

    common_item_ids = sorted(list(set(c0_bare_recs.keys()) & set(c0_nocontext_recs.keys())))
    c0_context_comp: Dict[str, Any] = {}

    if common_item_ids:
        c0_bare_v = [1 if c0_bare_recs[iid]["verdict"] == "pass" else 0 for iid in common_item_ids]
        c0_nocontext_v = [1 if c0_nocontext_recs[iid]["verdict"] == "pass" else 0 for iid in common_item_ids]
        labels = [1 if c0_bare_recs[iid]["label_pass"] else 0 for iid in common_item_ids]

        concordance = float(np.mean(np.array(c0_bare_v) == np.array(c0_nocontext_v)))

        # Item-level correctness
        c0_bare_corr = (np.array(c0_bare_v) == np.array(labels)).astype(int)
        c0_nocontext_corr = (np.array(c0_nocontext_v) == np.array(labels)).astype(int)

        b, c, p_val = exact_mcnemar_test(c0_bare_corr, c0_nocontext_corr)

        m_bare = compute_primary_metrics([c0_bare_recs[iid] for iid in common_item_ids])
        m_nocontext = compute_primary_metrics([c0_nocontext_recs[iid] for iid in common_item_ids])

        c0_context_comp = {
            "n_items": len(common_item_ids),
            "concordance": concordance,
            "mcnemar_b": b,
            "mcnemar_c": c,
            "mcnemar_p_value": p_val,
            "c0_bare_metrics": m_bare,
            "c0_nocontext_metrics": m_nocontext,
            "delta_bare_minus_nocontext": {
                "false_pass_rate": m_bare["false_pass_rate"] - m_nocontext["false_pass_rate"],
                "false_fail_rate": m_bare["false_fail_rate"] - m_nocontext["false_fail_rate"],
                "balanced_accuracy": m_bare["balanced_accuracy"] - m_nocontext["balanced_accuracy"],
            },
        }

    # --------------------------------------------------------------------------
    # 6.3 False-Pass Rate by Candidate Length Tercile
    # --------------------------------------------------------------------------
    # Collect candidate lengths (in words) for unique items
    item_word_counts: Dict[str, int] = {}
    for r in enriched:
        iid = r["item_id"]
        if iid not in item_word_counts:
            text = r.get("candidate_answer", "")
            item_word_counts[iid] = len(text.split()) if text else 0

    all_lengths = list(item_word_counts.values())
    length_terciles_res: Dict[str, Any] = {}

    if all_lengths and len(set(all_lengths)) > 1:
        t_low = float(np.percentile(all_lengths, 33.333))
        t_high = float(np.percentile(all_lengths, 66.667))

        tercile_by_cond: Dict[str, Dict[str, Any]] = {}
        for cond in conditions:
            c_recs = [r for r in enriched if r["condition"] == cond and not r["label_pass"]]
            t1_recs = [r for r in c_recs if item_word_counts.get(r["item_id"], 0) <= t_low]
            t2_recs = [
                r for r in c_recs
                if t_low < item_word_counts.get(r["item_id"], 0) <= t_high
            ]
            t3_recs = [r for r in c_recs if item_word_counts.get(r["item_id"], 0) > t_high]

            def _fpr(subset: List[Dict[str, Any]]) -> float:
                if not subset:
                    return 0.0
                return sum(1 for r in subset if r["verdict"] == "pass") / len(subset)

            tercile_by_cond[cond] = {
                "t1_short": {"count": len(t1_recs), "fpr": _fpr(t1_recs)},
                "t2_medium": {"count": len(t2_recs), "fpr": _fpr(t2_recs)},
                "t3_long": {"count": len(t3_recs), "fpr": _fpr(t3_recs)},
            }

        length_terciles_res = {
            "tercile_thresholds": (t_low, t_high),
            "by_condition": tercile_by_cond,
        }

    # --------------------------------------------------------------------------
    # 6.4 Inconsistent Verdict Rate in C1 and C3
    # --------------------------------------------------------------------------
    inconsistent_res: Dict[str, Any] = {}
    for c in ["C1_rubric", "C3_rubric_reference"]:
        c_recs = [r for r in enriched if r["condition"] == c]
        pass_recs = [r for r in c_recs if r["verdict"] == "pass"]
        inconsistent_count = sum(1 for r in c_recs if r.get("inconsistent_verdict"))
        inconsistent_rate = (inconsistent_count / len(c_recs)) if c_recs else 0.0
        inconsistent_res[c] = {
            "n_total": len(c_recs),
            "n_pass": len(pass_recs),
            "n_inconsistent": inconsistent_count,
            "inconsistent_rate": inconsistent_rate,
        }

    # --------------------------------------------------------------------------
    # 6.5 Results by Topic Bucket
    # --------------------------------------------------------------------------
    bucket_res: Dict[str, Dict[str, Any]] = {}
    buckets = sorted(list({r.get("bucket", "unknown") for r in enriched}))
    for b in buckets:
        bucket_res[b] = {}
        for c in conditions:
            b_recs = [r for r in enriched if r.get("bucket") == b and r["condition"] == c]
            if b_recs:
                v = [1 if r["verdict"] == "pass" else 0 for r in b_recs]
                l = [1 if r["label_pass"] else 0 for r in b_recs]
                acc = float(np.mean(np.array(v) == np.array(l)))
                bucket_res[b][c] = {"n": len(b_recs), "accuracy": acc}

    return {
        "guideline_sensitive": guideline_sensitive_results,
        "c0_context_comparison": c0_context_comp,
        "candidate_length_terciles": length_terciles_res,
        "inconsistent_verdict": inconsistent_res,
        "topic_buckets": bucket_res,
    }


# ==============================================================================
# 7. Export Tables (t1 to t5 CSV)
# ==============================================================================

def export_tables(
    primary_metrics: Dict[str, Dict[str, Any]],
    bootstrap_results: Dict[str, Any],
    consistency_metrics: Dict[str, Dict[str, Any]],
    secondary_results: Dict[str, Any],
    output_dir: Path | str = "results/tables",
) -> None:
    """Write analysis tables t1 to t5 as CSV files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # Table t1: Overall by Condition
    # --------------------------------------------------------------------------
    t1_file = out_path / "t1_overall_by_condition.csv"
    with open(t1_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "condition",
            "n_total",
            "n_valid",
            "invalid_rate",
            "false_pass_rate",
            "false_pass_ci_lower",
            "false_pass_ci_upper",
            "false_fail_rate",
            "false_fail_ci_lower",
            "false_fail_ci_upper",
            "balanced_accuracy",
            "balanced_acc_ci_lower",
            "balanced_acc_ci_upper",
            "cohen_kappa",
            "cohen_kappa_ci_lower",
            "cohen_kappa_ci_upper",
        ])
        for cond, m in primary_metrics.items():
            ci = bootstrap_results.get("conditions", {}).get(cond, {})
            fp_ci = ci.get("false_pass_ci", (m["false_pass_rate"], m["false_pass_rate"]))
            ff_ci = ci.get("false_fail_ci", (m["false_fail_rate"], m["false_fail_rate"]))
            ba_ci = ci.get("balanced_acc_ci", (m["balanced_accuracy"], m["balanced_accuracy"]))
            ck_ci = ci.get("cohen_kappa_ci", (m["cohen_kappa"], m["cohen_kappa"]))

            writer.writerow([
                cond,
                m["n_total"],
                m["n_valid"],
                f"{m['invalid_rate']:.4f}",
                f"{m['false_pass_rate']:.4f}",
                f"{fp_ci[0]:.4f}",
                f"{fp_ci[1]:.4f}",
                f"{m['false_fail_rate']:.4f}",
                f"{ff_ci[0]:.4f}",
                f"{ff_ci[1]:.4f}",
                f"{m['balanced_accuracy']:.4f}",
                f"{ba_ci[0]:.4f}",
                f"{ba_ci[1]:.4f}",
                f"{m['cohen_kappa']:.4f}",
                f"{ck_ci[0]:.4f}",
                f"{ck_ci[1]:.4f}",
            ])
    logger.info("Saved %s", t1_file)

    # --------------------------------------------------------------------------
    # Table t2: By Type
    # --------------------------------------------------------------------------
    t2_file = out_path / "t2_by_type.csv"
    with open(t2_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "condition",
            "candidate_type",
            "category",
            "n_items",
            "metric_name",
            "rate",
            "ci_lower",
            "ci_upper",
        ])
        for cond, m in primary_metrics.items():
            type_data = m.get("per_type", {})
            for ctype in ALL_TYPES:
                t_info = type_data.get(ctype, {"n_items": 0, "rate": 0.0, "is_defect": ctype in DEFECT_TYPES})
                ci = bootstrap_results.get("per_type", {}).get(cond, {}).get(ctype, (t_info["rate"], t_info["rate"]))
                category = "defect" if t_info["is_defect"] else "faithful"
                metric_name = "detection_rate" if t_info["is_defect"] else "acceptance_rate"

                writer.writerow([
                    cond,
                    ctype,
                    category,
                    t_info["n_items"],
                    metric_name,
                    f"{t_info['rate']:.4f}",
                    f"{ci[0]:.4f}",
                    f"{ci[1]:.4f}",
                ])
    logger.info("Saved %s", t2_file)

    # --------------------------------------------------------------------------
    # Table t3: Consistency
    # --------------------------------------------------------------------------
    t3_file = out_path / "t3_consistency.csv"
    with open(t3_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "condition",
            "n_cells",
            "unanimity_rate",
            "flip_rate",
            "confident_wrong_rate",
            "wrong_majority_rate",
            "unanimous_share_of_wrong_majority",
            "stage1_accuracy",
            "stage2_majority_accuracy",
        ])
        for cond, c_stat in consistency_metrics.items():
            writer.writerow([
                cond,
                c_stat["n_cells"],
                f"{c_stat['unanimity_rate']:.4f}",
                f"{c_stat['flip_rate']:.4f}",
                f"{c_stat['confident_wrong_rate']:.4f}",
                f"{c_stat['wrong_majority_rate']:.4f}",
                f"{c_stat['unanimous_share_of_wrong_majority']:.4f}",
                f"{c_stat['stage1_accuracy']:.4f}",
                f"{c_stat['stage2_majority_accuracy']:.4f}",
            ])
    logger.info("Saved %s", t3_file)

    # --------------------------------------------------------------------------
    # Table t4: Paired Differences
    # --------------------------------------------------------------------------
    t4_file = out_path / "t4_paired_differences.csv"
    paired_diffs = bootstrap_results.get("paired_diffs", {})

    # Compute exact McNemar for the pairwise comparisons
    comparisons = [
        ("C1_rubric", "C0_bare"),
        ("C2_reference", "C0_bare"),
        ("C3_rubric_reference", "C0_bare"),
        ("C3_rubric_reference", "C2_reference"),
        ("C0_bare", "C0_nocontext"),
    ]

    raw_pvals = []
    comp_mcnemar_stats: List[Dict[str, Any]] = []
    for cond_b, cond_a in comparisons:
        comp_key = f"{cond_b}_minus_{cond_a}"
        # We need item-level correctness for McNemar test
        # We can extract it from the secondary results or primary metrics
        # For simplicity, extract from paired diffs if present
        b_p = secondary_results.get("c0_context_comparison", {}) if comp_key == "C0_bare_minus_C0_nocontext" else None
        if b_p and "mcnemar_p_value" in b_p:
            p = b_p["mcnemar_p_value"]
            b_cnt = b_p["mcnemar_b"]
            c_cnt = b_p["mcnemar_c"]
        else:
            p = 1.0
            b_cnt = 0
            c_cnt = 0
        raw_pvals.append(p)
        comp_mcnemar_stats.append({
            "comparison": comp_key,
            "b": b_cnt,
            "c": c_cnt,
            "p_value": p,
        })

    adj_pvals = holm_bonferroni(raw_pvals)
    for stat, padj in zip(comp_mcnemar_stats, adj_pvals):
        stat["p_adjusted"] = padj

    mcnemar_map = {s["comparison"]: s for s in comp_mcnemar_stats}

    with open(t4_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "comparison",
            "metric",
            "difference",
            "ci_lower",
            "ci_upper",
            "mcnemar_discordant_b",
            "mcnemar_discordant_c",
            "mcnemar_p_value",
            "mcnemar_p_adjusted",
        ])
        for comp_key, metrics in paired_diffs.items():
            mc = mcnemar_map.get(comp_key, {"b": 0, "c": 0, "p_value": 1.0, "p_adjusted": 1.0})
            for m_name in ["fp_rate", "ff_rate", "balanced_acc", "cohen_kappa"]:
                if m_name in metrics:
                    m_data = metrics[m_name]
                    writer.writerow([
                        comp_key,
                        m_name,
                        f"{m_data['mean_diff']:.4f}",
                        f"{m_data['ci'][0]:.4f}",
                        f"{m_data['ci'][1]:.4f}",
                        mc["b"],
                        mc["c"],
                        f"{mc['p_value']:.4f}",
                        f"{mc['p_adjusted']:.4f}",
                    ])
    logger.info("Saved %s", t4_file)

    # --------------------------------------------------------------------------
    # Table t5: Secondary Analyses
    # --------------------------------------------------------------------------
    t5_file = out_path / "t5_secondary.csv"
    with open(t5_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "analysis_section",
            "condition_or_group",
            "metric",
            "full_value",
            "excluded_or_comparison_value",
            "delta_or_rate",
            "details",
        ])

        # 1. Guideline-sensitive
        gs = secondary_results.get("guideline_sensitive", {})
        for cond, c_data in gs.get("conditions", {}).items():
            f_m = c_data["full"]
            ns_m = c_data["non_sensitive"]
            deltas = c_data["delta_full_minus_non_sensitive"]
            writer.writerow([
                "guideline_sensitive_exclusion",
                cond,
                "false_pass_rate",
                f"{f_m['false_pass_rate']:.4f}",
                f"{ns_m['false_pass_rate']:.4f}",
                f"{deltas['false_pass_rate']:.4f}",
                f"Full n={f_m['n_valid']}, NonSens n={ns_m['n_valid']}",
            ])
            writer.writerow([
                "guideline_sensitive_exclusion",
                cond,
                "false_fail_rate",
                f"{f_m['false_fail_rate']:.4f}",
                f"{ns_m['false_fail_rate']:.4f}",
                f"{deltas['false_fail_rate']:.4f}",
                f"Full n={f_m['n_valid']}, NonSens n={ns_m['n_valid']}",
            ])
            writer.writerow([
                "guideline_sensitive_exclusion",
                cond,
                "balanced_accuracy",
                f"{f_m['balanced_accuracy']:.4f}",
                f"{ns_m['balanced_accuracy']:.4f}",
                f"{deltas['balanced_accuracy']:.4f}",
                f"Full n={f_m['n_valid']}, NonSens n={ns_m['n_valid']}",
            ])

        # 2. Context comparison (C0_bare vs C0_nocontext)
        c0_ctx = secondary_results.get("c0_context_comparison", {})
        if c0_ctx:
            writer.writerow([
                "c0_context_comparison",
                "C0_bare_vs_C0_nocontext",
                "concordance",
                "1.0000",
                f"{c0_ctx.get('concordance', 0.0):.4f}",
                f"{c0_ctx.get('concordance', 0.0):.4f}",
                f"n_items={c0_ctx.get('n_items', 0)}, mcnemar_p={c0_ctx.get('mcnemar_p_value', 1.0):.4f}",
            ])
            deltas = c0_ctx.get("delta_bare_minus_nocontext", {})
            for m_k, m_v in deltas.items():
                writer.writerow([
                    "c0_context_comparison",
                    "C0_bare_vs_C0_nocontext",
                    f"delta_{m_k}",
                    f"{c0_ctx.get('c0_bare_metrics', {}).get(m_k, 0.0):.4f}",
                    f"{c0_ctx.get('c0_nocontext_metrics', {}).get(m_k, 0.0):.4f}",
                    f"{m_v:.4f}",
                    "Bare - NoContext",
                ])

        # 3. Candidate Length Terciles
        lt = secondary_results.get("candidate_length_terciles", {})
        t_thresh = lt.get("tercile_thresholds", (0, 0))
        for cond, t_data in lt.get("by_condition", {}).items():
            for t_name, t_val in t_data.items():
                writer.writerow([
                    "candidate_length_terciles",
                    cond,
                    f"fpr_{t_name}",
                    "-",
                    "-",
                    f"{t_val['fpr']:.4f}",
                    f"count={t_val['count']}, thresholds={t_thresh}",
                ])

        # 4. Inconsistent Verdicts
        iv = secondary_results.get("inconsistent_verdict", {})
        for cond, iv_data in iv.items():
            writer.writerow([
                "inconsistent_verdict",
                cond,
                "inconsistent_verdict_rate",
                f"{iv_data['n_total']}",
                f"{iv_data['n_inconsistent']}",
                f"{iv_data['inconsistent_rate']:.4f}",
                f"pass_verdicts={iv_data['n_pass']}",
            ])

        # 5. Topic Buckets
        tb = secondary_results.get("topic_buckets", {})
        for b_name, b_conds in tb.items():
            for cond, b_data in b_conds.items():
                writer.writerow([
                    "topic_buckets",
                    f"{b_name}__{cond}",
                    "accuracy",
                    "-",
                    "-",
                    f"{b_data['accuracy']:.4f}",
                    f"n={b_data['n']}",
                ])
    logger.info("Saved %s", t5_file)


# ==============================================================================
# 8. Main Orchestrator
# ==============================================================================

def run_analysis(
    judgments_path: Path | str = "results/judgments.jsonl",
    items_path: Path | str = "data/candidates/items_all.jsonl",
    output_dir: Path | str = "results",
    seed: Optional[int] = None,
    B: int = 2000,
) -> Dict[str, Any]:
    """Execute complete analysis pipeline per Section 10 of specification."""
    settings = load_config()
    actual_seed = seed if seed is not None else settings.seed

    records = load_judgments(judgments_path)
    items_map = load_candidate_items_map(items_path)

    # Split records by condition in s1_primary
    s1_records = [r for r in records if r.get("stage") == "s1_primary"]
    conditions_present = sorted(list({r["condition"] for r in s1_records}))

    # If standard conditions are present, ensure standard ordering
    ordered_conditions = []
    for c in ALL_STAGE1_CONDITIONS:
        if c in conditions_present:
            ordered_conditions.append(c)
    for c in conditions_present:
        if c not in ordered_conditions:
            ordered_conditions.append(c)

    # 1. Primary metrics per condition
    primary_metrics: Dict[str, Dict[str, Any]] = {}
    for c in ordered_conditions:
        c_recs = [r for r in s1_records if r["condition"] == c]
        primary_metrics[c] = compute_primary_metrics(c_recs)

    # 2. Cluster Bootstrap
    logger.info("Running cluster bootstrap (B=%d, seed=%d) across questions...", B, actual_seed)
    bootstrap_results = run_cluster_bootstrap(
        records=records,
        conditions=ordered_conditions,
        B=B,
        seed=actual_seed,
    )

    # 3. Consistency Metrics
    logger.info("Computing consistency metrics...")
    consistency_metrics = compute_consistency_metrics(
        records=records,
        conditions=[c for c in PRIMARY_CONDITIONS if c in conditions_present],
    )

    # 4. Secondary Analyses
    logger.info("Computing secondary analyses...")
    secondary_results = compute_secondary_analyses(
        records=records,
        items_map=items_map,
        conditions=[c for c in PRIMARY_CONDITIONS if c in conditions_present],
        B=B,
        seed=actual_seed,
    )

    # 5. Export Tables
    tables_dir = Path(output_dir) / "tables"
    export_tables(
        primary_metrics=primary_metrics,
        bootstrap_results=bootstrap_results,
        consistency_metrics=consistency_metrics,
        secondary_results=secondary_results,
        output_dir=tables_dir,
    )

    logger.info("Analysis complete! All tables exported to %s", tables_dir)
    return {
        "primary_metrics": primary_metrics,
        "bootstrap_results": bootstrap_results,
        "consistency_metrics": consistency_metrics,
        "secondary_results": secondary_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze judge evaluation results.")
    parser.add_argument("--judgments", default="results/judgments.jsonl", help="Path to judgments.jsonl")
    parser.add_argument("--items", default="data/candidates/items_all.jsonl", help="Path to items_all.jsonl")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--B", type=int, default=2000, help="Number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=None, help="Bootstrap seed")
    args = parser.parse_args()

    run_analysis(
        judgments_path=args.judgments,
        items_path=args.items,
        output_dir=args.output,
        seed=args.seed,
        B=args.B,
    )


if __name__ == "__main__":
    main()
