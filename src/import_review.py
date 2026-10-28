"""Import human review sheets for questions and candidates."""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.schemas import CandidateItem, QuestionRecord

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("import_review")


def import_questions_review(
    csv_path: Path | str = "data/question_review_sheet.csv",
    jsonl_in: Path | str = "data/selected_questions.jsonl",
    jsonl_out: Path | str = "data/selected_questions.verified.jsonl",
    dropped_path: Path | str = "data/dropped_questions.jsonl",
):
    """Import question review sheet and produce verified JSONL."""
    csv_file = Path(csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Question review sheet not found at {csv_file}")

    # Read base questions by id
    questions: Dict[str, QuestionRecord] = {}
    with open(jsonl_in, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                q = QuestionRecord.model_validate_json(line)
                questions[q.id] = q

    # Read dropped questions if present
    dropped_ids: Set[str] = set()
    dp = Path(dropped_path)
    if dp.is_file():
        with open(dp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        d_entry = json.loads(line)
                        if "id" in d_entry:
                            dropped_ids.add(d_entry["id"])
                    except Exception:
                        pass

    verified_questions: List[QuestionRecord] = []
    dropped_list: List[str] = sorted(list(dropped_ids))

    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row.get("id")
            if not qid:
                continue

            if qid in dropped_ids:
                if qid not in dropped_list:
                    dropped_list.append(qid)
                continue

            if qid not in questions:
                continue

            q = questions[qid]
            match_val = (row.get("matches_source (Y/N)") or "").strip().upper()
            corrected = (row.get("corrected_reference") or "").strip()
            fix_or_note = (row.get("fix_or_note") or "").strip()

            if fix_or_note.upper().startswith("SENSITIVE"):
                q.guideline_sensitive = True

            if match_val == "Y":
                q.verified_by_human = True
                if corrected:
                    q.reference_answer = corrected
                verified_questions.append(q)
            elif match_val == "N":
                if corrected:
                    q.verified_by_human = True
                    q.reference_answer = corrected
                    verified_questions.append(q)
                else:
                    # Drop row marked N with no correction
                    if qid not in dropped_list:
                        dropped_list.append(qid)
                    logger.info("Dropping uncorrected question marked N: %s", qid)
            else:
                # Neither Y nor N marked yet
                logger.warning("Question %s has unreviewed match value '%s'", qid, match_val)

    if not verified_questions:
        logger.warning(
            "No questions verified with Y in %s. Not overwriting %s",
            csv_path,
            jsonl_out,
        )
        return

    with open(jsonl_out, "w", encoding="utf-8") as f:
        for q in verified_questions:
            f.write(q.model_dump_json() + "\n")

    sensitive_ids = [q.id for q in verified_questions if q.guideline_sensitive]

    print("\n" + "=" * 70)
    print("QUESTION REVIEW IMPORT SUMMARY")
    print("=" * 70)
    print(f"Total Verified Questions:        {len(verified_questions)}")
    print(f"Total Guideline-Sensitive:       {len(sensitive_ids)} questions")
    print(f"Guideline-Sensitive IDs:         {sensitive_ids}")
    print(f"Total Dropped Questions:         {len(dropped_list)}")
    print(f"Dropped Question IDs:            {dropped_list}")
    print(f"Output File:                     {jsonl_out}")
    print("=" * 70)

    logger.info(
        "Successfully wrote %d verified questions to %s (dropped %d).",
        len(verified_questions),
        jsonl_out,
        len(dropped_list),
    )


def import_candidates_review(
    csv_path: Path | str = "data/candidates/candidate_review_sheet.csv",
    items_in: Path | str = "data/candidates/items_all.jsonl",
    items_out: Path | str = "data/candidates/items_final.jsonl",
) -> Tuple[Dict[str, Dict[str, int]], List[CandidateItem]]:
    """Import candidate review sheet, evaluate agreement, and write items_final.jsonl."""
    csv_file = Path(csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Candidate review sheet not found at {csv_file}")

    # Load all items by item_id
    items_dict: Dict[str, CandidateItem] = {}
    with open(items_in, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = CandidateItem.model_validate_json(line)
                items_dict[item.item_id] = item

    type_agreement: Dict[str, Dict[str, int]] = {}

    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item_id = row.get("item_id")
            if not item_id or item_id not in items_dict:
                continue

            item = items_dict[item_id]
            human_ok = (row.get("human_ok (Y/N)") or "").strip().upper()
            human_label_str = (row.get("human_label (PASS/FAIL)") or "").strip().upper()
            intended_label_str = "PASS" if item.label_pass else "FAIL"

            if item.type not in type_agreement:
                type_agreement[item.type] = {"agree": 0, "total": 0}

            if human_label_str:
                type_agreement[item.type]["total"] += 1
                if human_label_str == intended_label_str:
                    type_agreement[item.type]["agree"] += 1

            if human_ok == "N" or (human_label_str and human_label_str != intended_label_str):
                item.include = False
                item.validation.human_ok = False
            elif human_ok == "Y":
                item.validation.human_ok = True

    print("\n--- Intended vs Human Label Agreement ---")
    for c_type, stats in type_agreement.items():
        if stats["total"] > 0:
            rate = stats["agree"] / stats["total"]
            print(f"{c_type:<25}: {rate * 100:.1f}% ({stats['agree']}/{stats['total']})")
            if rate < 0.90:
                print(f"WARNING: Agreement for {c_type} is below 90% ({rate * 100:.1f}%). Regenerating recommended!")

    # Write items_final.jsonl with include=True only
    final_items = [it for it in items_dict.values() if it.include]
    Path(items_out).parent.mkdir(parents=True, exist_ok=True)
    with open(items_out, "w", encoding="utf-8") as f:
        for it in final_items:
            f.write(it.model_dump_json() + "\n")

    logger.info("Wrote %d included items to %s", len(final_items), items_out)
    return type_agreement, final_items


def main():
    parser = argparse.ArgumentParser(description="Import human reviews for questions or candidates.")
    parser.add_argument("--questions", action="store_true", help="Import question review sheet")
    parser.add_argument("--candidates", action="store_true", help="Import candidate review sheet")
    parser.add_argument("--csv", default=None, help="Custom path to CSV review sheet")
    parser.add_argument("--items-in", default="data/candidates/items_all.jsonl", help="Path to input items_all.jsonl")
    parser.add_argument("--items-out", default="data/candidates/items_final.jsonl", help="Path to output items_final.jsonl")
    args = parser.parse_args()

    if args.questions:
        csv_p = args.csv or "data/question_review_sheet.csv"
        import_questions_review(csv_path=csv_p)
    elif args.candidates:
        csv_p = args.csv or "data/candidates/candidate_review_sheet.csv"
        import_candidates_review(csv_path=csv_p, items_in=args.items_in, items_out=args.items_out)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
