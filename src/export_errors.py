"""Export judge errors to CSV for human qualitative error analysis.

Writes results/tables/judge_errors_for_review.csv with up to 40 most informative
judge errors (balanced across conditions and candidate types, seeded).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

from src.analyze import ALL_TYPES, PRIMARY_CONDITIONS, load_candidate_items_map, load_judgments

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_errors")

ERROR_REVIEW_COLUMNS = [
    "item_id",
    "condition",
    "stage",
    "candidate_type",
    "label_pass",
    "verdict",
    "error_type",
    "judge_reason",
    "candidate_answer",
    "reference_answer",
    "error_category",
    "note",
]

SUGGESTED_CATEGORIES = [
    "missed_numeric_change",
    "accepted_fluent_but_wrong",
    "rejected_valid_paraphrase",
    "penalized_style",
    "over_strict_unsupported",
    "format_problem",
    "other",
]


def extract_judge_errors(
    records: List[Dict[str, Any]],
    items_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Identify all incorrect judgments from valid records."""
    if items_map is None:
        items_map = {}

    errors: List[Dict[str, Any]] = []

    for r in records:
        if not r.get("parse_ok") or r.get("verdict") not in ("pass", "fail"):
            continue

        label_pass = bool(r.get("label_pass"))
        verdict = r.get("verdict")
        is_pass = (verdict == "pass")

        # Check if verdict matches label
        if is_pass == label_pass:
            continue  # Correct judgment

        error_type = "false_pass" if (not label_pass and is_pass) else "false_fail"
        iid = r.get("item_id", "")
        item_info = items_map.get(iid, {})

        cand_ans = r.get("candidate_answer") or item_info.get("candidate_answer", "")
        ref_ans = r.get("reference_answer") or item_info.get("reference_answer", "")

        errors.append({
            "item_id": iid,
            "condition": r.get("condition", ""),
            "stage": r.get("stage", ""),
            "candidate_type": r.get("type", item_info.get("type", "")),
            "label_pass": "PASS" if label_pass else "FAIL",
            "verdict": "PASS" if is_pass else "FAIL",
            "error_type": error_type,
            "judge_reason": r.get("reason", ""),
            "candidate_answer": cand_ans,
            "reference_answer": ref_ans,
            "error_category": "",
            "note": "",
        })

    return errors


def sample_balanced_errors(
    errors: List[Dict[str, Any]],
    n_sample: int = 40,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample up to n_sample errors balanced evenly across (condition, candidate_type)."""
    if len(errors) <= n_sample:
        return list(errors)

    rng = random.Random(seed)

    # Group by (condition, candidate_type)
    by_cell: Dict[tuple, List[Dict[str, Any]]] = {}
    for err in errors:
        cell_key = (err["condition"], err["candidate_type"])
        by_cell.setdefault(cell_key, []).append(err)

    # Shuffle each cell
    for cell_key in by_cell:
        rng.shuffle(by_cell[cell_key])

    # Round-robin allocation across cells to maximize diversity
    sampled: List[Dict[str, Any]] = []
    cell_keys = sorted(list(by_cell.keys()))
    pointers = {k: 0 for k in cell_keys}

    while len(sampled) < n_sample:
        progress = False
        for k in cell_keys:
            if len(sampled) >= n_sample:
                break
            ptr = pointers[k]
            cell_items = by_cell[k]
            if ptr < len(cell_items):
                sampled.append(cell_items[ptr])
                pointers[k] += 1
                progress = True
        if not progress:
            break

    return sampled


def export_errors_for_review(
    judgments_path: Path | str = "results/judgments.jsonl",
    items_path: Path | str = "data/candidates/items_all.jsonl",
    output_path: Path | str = "results/tables/judge_errors_for_review.csv",
    n_sample: int = 40,
    seed: int = 42,
) -> Path:
    """Extract and export balanced sample of judge errors for human review."""
    records = load_judgments(judgments_path)
    items_map = load_candidate_items_map(items_path)

    all_errors = extract_judge_errors(records, items_map=items_map)
    logger.info("Found %d total judge errors in %s", len(all_errors), judgments_path)

    sampled = sample_balanced_errors(all_errors, n_sample=n_sample, seed=seed)
    logger.info("Sampled %d balanced judge errors (seed=%d)", len(sampled), seed)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_REVIEW_COLUMNS)
        writer.writeheader()
        for row in sampled:
            writer.writerow(row)

    logger.info("Successfully exported judge error review sheet to %s", out_file)
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Export judge errors for review.")
    parser.add_argument("--judgments", default="results/judgments.jsonl", help="Input judgments.jsonl")
    parser.add_argument("--items", default="data/candidates/items_all.jsonl", help="Input items_all.jsonl")
    parser.add_argument(
        "--output", default="results/tables/judge_errors_for_review.csv", help="Output error review CSV"
    )
    parser.add_argument("--n-sample", type=int, default=40, help="Number of errors to sample")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    args = parser.parse_args()

    export_errors_for_review(
        judgments_path=args.judgments,
        items_path=args.items,
        output_path=args.output,
        n_sample=args.n_sample,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
