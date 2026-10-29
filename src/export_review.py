"""Export candidate answer variants to CSV for human review."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Set, Tuple

from src.schemas import CandidateItem
from src.validate_candidates import load_dropped_question_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_review")

REVIEW_COLUMNS = [
    "item_id",
    "type",
    "question",
    "reference_answer",
    "candidate_answer",
    "intended_label (PASS/FAIL)",
    "edit_info",
    "human_label (PASS/FAIL)",
    "human_ok (Y/N)",
    "note",
]


def format_edit_info(item: CandidateItem) -> str:
    """Format human-readable edit information for defect variants."""
    if item.type == "subtle_error" and item.edit:
        return f"original: '{item.edit.get('original', '')}' -> replacement: '{item.edit.get('replacement', '')}'"
    elif item.type == "incomplete" and item.dropped_key_points:
        return f"dropped: {item.dropped_key_points}"
    elif item.type == "unsupported_addition" and item.added_claims:
        return f"added: {item.added_claims}"
    elif item.type == "off_target" and item.off_target_topic:
        return f"topic: {item.off_target_topic}"
    return ""


def sample_candidates_for_review(
    items: List[CandidateItem],
    seed: int = 42,
    dropped_ids: Optional[Set[str]] = None,
) -> Tuple[List[CandidateItem], Dict[str, Dict[str, int]]]:
    """Sample candidate items according to Section 7.5 sampling rule:

    - 100% of subtle_error, faithful_concise, and faithful_spoken
    - random 40% of incomplete, unsupported_addition, and off_target (seeded)
    """
    if dropped_ids is None:
        dropped_ids = set()

    # Filter out dropped question IDs AND invalid items (keep only auto_ok=True)
    valid_items = [
        it for it in items
        if it.question_id not in dropped_ids and it.question_id != "q006" and it.validation.auto_ok
    ]

    # Group by candidate type
    by_type: Dict[str, List[CandidateItem]] = {}
    for it in valid_items:
        by_type.setdefault(it.type, []).append(it)

    rng = random.Random(seed)
    sampled_items: List[CandidateItem] = []
    stats: Dict[str, Dict[str, int]] = {}

    for c_type in [
        "subtle_error",
        "faithful_concise",
        "faithful_spoken",
        "incomplete",
        "unsupported_addition",
        "off_target",
    ]:
        type_list = by_type.get(c_type, [])
        total_type = len(type_list)
        if c_type in ("subtle_error", "faithful_concise", "faithful_spoken"):
            # 100% reviewed
            chosen = list(type_list)
        else:
            # 40% reviewed (seeded)
            sample_size = math.ceil(total_type * 0.40)
            chosen = rng.sample(type_list, sample_size) if total_type > 0 else []

        sampled_items.extend(chosen)
        stats[c_type] = {"total": total_type, "sampled": len(chosen)}

    return sampled_items, stats


def export_candidates_review(
    input_path: Path | str = "data/candidates/items_all.jsonl",
    output_path: Path | str = "data/candidates/candidate_review_sheet.csv",
    seed: int = 42,
    data_dir: Path | str = "data",
) -> None:
    """Export candidate review sheet (candidate_review_sheet.csv) with sampling summary."""
    in_file = Path(input_path)
    out_file = Path(output_path)

    if not in_file.is_file():
        logger.error("Input candidates file not found: %s", in_file)
        raise FileNotFoundError(f"Input file {in_file} does not exist.")

    items: List[CandidateItem] = []
    with open(in_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    items.append(CandidateItem.model_validate_json(line))
                except Exception as e:
                    logger.warning("Skipping unparseable CandidateItem line: %s", e)

    dropped_ids = load_dropped_question_ids(data_dir)
    sampled_items, stats = sample_candidates_for_review(items, seed=seed, dropped_ids=dropped_ids)

    # Print review sampling rule and summary
    print("\n" + "=" * 70)
    print("CANDIDATE REVIEW SAMPLING SUMMARY (Section 7.5)")
    print("Rule: 100% of subtle_error, faithful_concise, faithful_spoken;")
    print("      Random 40% of incomplete, unsupported_addition, off_target.")
    print("=" * 70)
    print(f"{'Candidate Type':<25} {'Total':<10} {'Sampled':<10} {'Coverage':<10}")
    print("-" * 55)
    total_all = sum(s["total"] for s in stats.values())
    total_sampled = sum(s["sampled"] for s in stats.values())

    for c_type, s in stats.items():
        pct = (s["sampled"] / s["total"] * 100) if s["total"] > 0 else 0.0
        print(f"{c_type:<25} {s['total']:<10} {s['sampled']:<10} {pct:.1f}%")
    print("-" * 55)
    overall_pct = (total_sampled / total_all * 100) if total_all > 0 else 0.0
    print(f"{'OVERALL':<25} {total_all:<10} {total_sampled:<10} {overall_pct:.1f}%\n")

    # Ensure parent output directory exists
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Write CSV with utf-8-sig
    with open(out_file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for it in sampled_items:
            writer.writerow(
                {
                    "item_id": it.item_id,
                    "type": it.type,
                    "question": it.question,
                    "reference_answer": it.reference_answer,
                    "candidate_answer": it.candidate_answer,
                    "intended_label (PASS/FAIL)": "PASS" if it.label_pass else "FAIL",
                    "edit_info": format_edit_info(it),
                    "human_label (PASS/FAIL)": "",
                    "human_ok (Y/N)": "",
                    "note": "",
                }
            )

    logger.info("Successfully exported %d candidate review items to %s", len(sampled_items), out_file)


def main():
    parser = argparse.ArgumentParser(description="Export candidate answers to review sheet CSV.")
    parser.add_argument("--input", default="data/candidates/items_all.jsonl", help="Input items_all.jsonl")
    parser.add_argument(
        "--output", default="data/candidates/candidate_review_sheet.csv", help="Output review CSV"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 40% sampling")
    parser.add_argument("--data-dir", default="data", help="Directory containing questions and dropped_questions.jsonl")
    args = parser.parse_args()

    export_candidates_review(
        input_path=args.input,
        output_path=args.output,
        seed=args.seed,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
