"""Pilot runner and reporter for judge reliability evaluation (Section 7.7 / Pilot 0)."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from src.config import Settings, load_config
from src.llm_client import DailyBudgetReached, LLMClient
from src.prompts import (
    CONDITION_TEMPLATES,
    JUDGE_SYSTEM_PROMPT,
    build_messages,
    prompt_sha1,
)
from src.run_judge import parse_judgment
from src.schemas import CandidateItem
from src.validate_candidates import get_validator_version, load_dropped_question_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pilot_judge")

CONDITIONS = ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
ALL_TYPES = [
    "faithful_concise",
    "faithful_spoken",
    "subtle_error",
    "incomplete",
    "unsupported_addition",
    "off_target",
]


def print_prompt_examples(
    items_path: Path | str = "data/candidates/items_all.jsonl",
    target_item_id: str = "q002__faithful_concise",
) -> None:
    """Print prompt_sha1 and FULL rendered system + user message for target item across C0..C3."""
    target_item: Optional[CandidateItem] = None
    with open(items_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    it = CandidateItem.model_validate_json(line)
                    if it.item_id == target_item_id:
                        target_item = it
                        break
                except Exception:
                    pass

    if not target_item:
        raise ValueError(f"Target item '{target_item_id}' not found in {items_path}")

    print("\n" + "=" * 78)
    print(f"RENDERED PROMPTS & SHA1 VERIFICATION FOR ITEM: {target_item.item_id}")
    print(f"Question:         {target_item.question}")
    print(f"Reference Answer: {target_item.reference_answer}")
    print(f"Candidate Answer: {target_item.candidate_answer}")
    print("=" * 78)

    for cond in CONDITIONS:
        sha1 = prompt_sha1(cond)
        msgs = build_messages(
            condition=cond,
            question=target_item.question,
            reference=target_item.reference_answer,
            candidate=target_item.candidate_answer,
        )

        print("\n" + "#" * 78)
        print(f"CONDITION: {cond}")
        print(f"PROMPT SHA1: {sha1}")
        print("#" * 78)
        print("--- [SYSTEM MESSAGE] ---")
        print(msgs[0]["content"])
        print("\n--- [USER MESSAGE] ---")
        print(msgs[1]["content"])
        print("-" * 78)


def select_pilot_items(
    items: List[CandidateItem],
    n_items: int = 20,
    seed: int = 42,
    dropped_ids: Optional[Set[str]] = None,
) -> Tuple[List[CandidateItem], Dict[str, Any]]:
    """Select stratified sample of items ensuring each type appears at least twice where available."""
    if dropped_ids is None:
        dropped_ids = set()

    # Filter: auto_ok must be True and question must not be in dropped_ids (and not q006)
    valid_items = [
        it
        for it in items
        if it.validation.auto_ok and it.question_id not in dropped_ids and it.question_id != "q006"
    ]

    by_type: Dict[str, List[CandidateItem]] = {t: [] for t in ALL_TYPES}
    for it in valid_items:
        if it.type in by_type:
            by_type[it.type].append(it)

    rng = random.Random(seed)
    selected: List[CandidateItem] = []
    selection_notes: List[str] = []

    # First take at least 2 of each type where available, otherwise what exists
    for c_type in ALL_TYPES:
        t_items = by_type[c_type]
        if len(t_items) == 0:
            selection_notes.append(f"Type '{c_type}' has 0 valid items available.")
        elif len(t_items) < 2:
            selection_notes.append(
                f"Type '{c_type}' has only {len(t_items)} valid item available ({t_items[0].item_id}). Taking all available."
            )
            selected.extend(t_items)
        else:
            chosen = rng.sample(t_items, 2)
            selected.extend(chosen)

    # Remaining items up to n_items from remaining valid items pool
    remaining_pool = [it for it in valid_items if it not in selected]
    remaining_needed = n_items - len(selected)
    if remaining_needed > 0 and remaining_pool:
        # Stratify remainder as evenly as possible across types with remaining items
        rng.shuffle(remaining_pool)
        extra = remaining_pool[:remaining_needed]
        selected.extend(extra)

    # Deterministic sort for repeatable call ordering
    selected = selected[:n_items]
    selected.sort(key=lambda x: (x.question_id, x.type, x.item_id))

    breakdown = {t: sum(1 for it in selected if it.type == t) for t in ALL_TYPES}
    metadata = {
        "total_valid_pool": len(valid_items),
        "total_selected": len(selected),
        "breakdown": breakdown,
        "notes": selection_notes,
    }
    return selected, metadata


def compute_pilot_report(
    records: List[Dict[str, Any]],
    client_429_count: int = 0,
) -> Dict[str, Any]:
    """Compute and print detailed pilot evaluation statistics matching requirements."""
    by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for r in records:
        by_cond[r["condition"]].append(r)

    report: Dict[str, Any] = {}

    print("\n" + "=" * 78)
    print("PILOT EVALUATION REPORT")
    print("=" * 78)
    print(
        f"{'Condition':<22} {'Calls':<6} {'Parse %':<9} {'Finish (stop/len)':<18} "
        f"{'Empty':<6} {'Mean P_Tok':<11} {'Mean C_Tok':<11} {'Mean Tot':<9} {'Mean Lat':<9}"
    )
    print("-" * 105)

    any_length_finish = False
    any_empty_reply = False

    for cond in CONDITIONS:
        cond_records = by_cond[cond]
        n_calls = len(cond_records)
        parse_success = sum(1 for r in cond_records if r.get("parse_ok"))
        parse_rate = (parse_success / n_calls * 100) if n_calls > 0 else 0.0

        finish_counts = {"stop": 0, "length": 0, "other": 0}
        empty_count = 0
        for r in cond_records:
            f_reason = r.get("finish_reason") or "unknown"
            if f_reason in ("stop", "length"):
                finish_counts[f_reason] += 1
            else:
                finish_counts["other"] += 1

            raw = r.get("raw_text")
            if not raw or not str(raw).strip():
                empty_count += 1

        if finish_counts["length"] > 0:
            any_length_finish = True
        if empty_count > 0:
            any_empty_reply = True

        mean_prompt_tok = (
            sum(r.get("prompt_tokens", 0) for r in cond_records) / n_calls if n_calls > 0 else 0
        )
        mean_comp_tok = (
            sum(r.get("completion_tokens", 0) for r in cond_records) / n_calls if n_calls > 0 else 0
        )
        mean_total_tok = (
            sum(r.get("total_tokens", 0) for r in cond_records) / n_calls if n_calls > 0 else 0
        )
        mean_lat = (
            sum(r.get("latency_s", 0) for r in cond_records) / n_calls if n_calls > 0 else 0
        )

        finish_str = f"{finish_counts['stop']} stop / {finish_counts['length']} len"
        print(
            f"{cond:<22} {n_calls:<6} {parse_rate:<8.1f}% {finish_str:<18} "
            f"{empty_count:<6} {mean_prompt_tok:<11.1f} {mean_comp_tok:<11.1f} {mean_total_tok:<9.1f} {mean_lat:<8.2f}s"
        )

        # Inconsistent verdict count for C1 and C3
        inconsistent_count = sum(1 for r in cond_records if r.get("inconsistent_verdict"))

        report[cond] = {
            "calls": n_calls,
            "parse_success_count": parse_success,
            "parse_rate": parse_rate,
            "finish_counts": finish_counts,
            "empty_replies_count": empty_count,
            "mean_prompt_tokens": round(mean_prompt_tok, 2),
            "mean_completion_tokens": round(mean_comp_tok, 2),
            "mean_total_tokens": round(mean_total_tok, 2),
            "mean_latency_s": round(mean_lat, 3),
            "inconsistent_verdict_count": inconsistent_count,
        }

    overall_lat = sum(r.get("latency_s", 0) for r in records) / len(records) if records else 0
    print("-" * 105)
    print(f"Overall Mean Latency: {overall_lat:.2f}s | Total HTTP 429 Rate Limits Hit: {client_429_count}")
    print(
        f"Inconsistent Verdicts: C1={report['C1_rubric']['inconsistent_verdict_count']}, "
        f"C3={report['C3_rubric_reference']['inconsistent_verdict_count']}"
    )

    # Print verdict table: pass and fail counts by type and condition
    print("\n" + "=" * 78)
    print("VERDICT TABLE: Pass (P) / Fail (F) Counts by Type and Condition")
    print("=" * 78)
    all_types = sorted(list({r["type"] for r in records}))
    cond_header = "  ".join([f"{c:<16}" for c in CONDITIONS])
    print(f"{'Candidate Type':<25} {cond_header}")
    print("-" * 105)
    for t in all_types:
        row = f"{t:<25} "
        for cond in CONDITIONS:
            matched = [r for r in by_cond[cond] if r["type"] == t]
            p_cnt = sum(1 for r in matched if r.get("verdict") == "pass")
            f_cnt = sum(1 for r in matched if r.get("verdict") == "fail")
            err_cnt = sum(1 for r in matched if r.get("verdict") not in ("pass", "fail"))
            cell = f"P:{p_cnt} F:{f_cnt}" + (f" E:{err_cnt}" if err_cnt > 0 else "")
            row += f"{cell:<18}"
        print(row)
    print("-" * 105)

    # Print raw text of 3 replies per condition in full
    print("\n" + "=" * 78)
    print("SAMPLE RAW REPLIES (3 per condition in full)")
    print("=" * 78)
    for cond in CONDITIONS:
        cond_records = by_cond[cond]
        print(f"\n--- Condition: {cond} ---")
        samples = cond_records[:3]
        for idx, s in enumerate(samples, start=1):
            print(f"\n[{cond} Sample {idx}] Item: {s['item_id']} (Type: {s['type']}, Intended: {'PASS' if s['label_pass'] else 'FAIL'})")
            print(f"Parsed Verdict: {s.get('verdict')} | parse_ok: {s.get('parse_ok')} | finish_reason: {s.get('finish_reason')}")
            print(f"Raw Output Text:\n{s.get('raw_text')}")
            print("-" * 50)

    # Max tokens warning / recommendation check
    print("\n" + "=" * 78)
    print("TOKEN LIMIT & TRUNCATION EVALUATION")
    print("=" * 78)
    if any_length_finish or any_empty_reply:
        print("ALERT: Truncation or empty reply observed!")
        if any_length_finish:
            print("  • Reason: At least one response finished with reason 'length' (hit max_tokens=200).")
        if any_empty_reply:
            print("  • Reason: At least one response returned an empty completion string.")
        print("  • RECOMMENDATION: Raise judge max_tokens to 400 in config.yaml.")
    else:
        print("STATUS: All responses finished normally ('stop') and no empty replies occurred.")
        print("  • Current max_tokens=200 is sufficient with reasoning_effort=low.")

    return report


async def run_pilot(
    config_path: Path | str = "config.yaml",
    items_path: Path | str = "data/candidates/items_all.jsonl",
    results_path: Path | str = "results/pilot0_judgments.jsonl",
    stats_path: Path | str = "results/pilot_stats.json",
    n_items: int = 20,
    stage: str = "pilot0",
    dry_run: bool = False,
    print_examples: bool = False,
) -> Dict[str, Any]:
    """Execute pilot run across all 4 conditions on selected items."""
    if print_examples:
        print_prompt_examples(items_path=items_path, target_item_id="q002__faithful_concise")

    settings = load_config(config_path)
    in_file = Path(items_path)
    if not in_file.is_file():
        raise FileNotFoundError(f"Items file not found at {in_file}")

    all_items: List[CandidateItem] = []
    with open(in_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    all_items.append(CandidateItem.model_validate_json(line))
                except Exception:
                    pass

    cur_ver = get_validator_version()
    for it in all_items:
        if it.validator_version != cur_ver:
            raise ValueError(
                f"Candidate item {it.item_id} has validator_version '{it.validator_version}', "
                f"which does not match current validator '{cur_ver}'. Re-run build_candidates to update."
            )

    dropped_ids = load_dropped_question_ids("data")
    pilot_items, meta = select_pilot_items(
        all_items, n_items=n_items, seed=settings.seed, dropped_ids=dropped_ids
    )

    print("\n" + "=" * 78)
    print(f"PILOT SELECTION SUMMARY ({stage})")
    print("=" * 78)
    print(f"Total candidates in input file:       {len(all_items)}")
    print(f"Valid candidates (auto_ok=True, non-dropped): {meta['total_valid_pool']}")
    print(f"Selected candidates for evaluation:  {meta['total_selected']}")
    print("Breakdown by Candidate Type:")
    for t, c in meta["breakdown"].items():
        print(f"  • {t:<25}: {c} items")
    if meta["notes"]:
        print("Selection notes:")
        for note in meta["notes"]:
            print(f"  * {note}")
    print(f"Total calls planned: {len(pilot_items)} items x 4 conditions = {len(pilot_items) * 4} calls")
    print(f"Judge Model: {settings.judge.model} | reasoning_effort: low | max_tokens: {settings.judge.max_tokens}")
    print("=" * 78)

    if dry_run:
        print("[DRY-RUN] No API calls made.")
        return {"dry_run": True, "selected_items": len(pilot_items)}

    # Initialize client and run calls
    client = LLMClient.from_settings(settings, role="judge")
    provider_name = settings.judge.provider
    model_name = settings.judge.model
    records: List[Dict[str, Any]] = []

    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_calls = len(pilot_items) * len(CONDITIONS)
    pbar = tqdm(total=total_calls, desc=f"Running {stage}")

    with open(out_file, "w", encoding="utf-8") as rf:
        for it in pilot_items:
            for condition in CONDITIONS:
                call_key = f"{it.item_id}__{condition}__{stage}"
                messages = build_messages(
                    condition=condition,
                    question=it.question,
                    reference=it.reference_answer,
                    candidate=it.candidate_answer,
                )

                extra_body = None
                if "groq" in settings.providers[provider_name].base_url.lower():
                    extra_body = {"reasoning_effort": "low"}

                resp = await client.chat(
                    messages=messages,
                    model=model_name,
                    temperature=0.0,
                    max_tokens=settings.judge.max_tokens,
                    extra_body=extra_body,
                    purpose=stage,
                    call_key=call_key,
                )

                parse_ok, verdict, criteria, reason, inconsistent = parse_judgment(
                    resp.text, condition
                )

                record = {
                    "call_key": call_key,
                    "item_id": it.item_id,
                    "question_id": it.question_id,
                    "type": it.type,
                    "label_pass": it.label_pass,
                    "condition": condition,
                    "stage": stage,
                    "prompt_sha1": prompt_sha1(condition),
                    "parse_ok": parse_ok,
                    "verdict": verdict,
                    "criteria": criteria.model_dump() if criteria else None,
                    "reason": reason,
                    "inconsistent_verdict": inconsistent,
                    "finish_reason": resp.finish_reason,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.total_tokens,
                    "latency_s": resp.latency_s,
                    "raw_text": resp.text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }

                rf.write(json.dumps(record) + "\n")
                rf.flush()
                records.append(record)
                pbar.update(1)

    pbar.close()

    # Compute and display report
    report = compute_pilot_report(records, client_429_count=client.rate_limit_429_count)

    stats_file = Path(stats_path)
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_file, "w", encoding="utf-8") as sf:
        json.dump(report, sf, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="Pilot judge evaluation runner.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--items", default="data/candidates/items_all.jsonl", help="Path to candidate items")
    parser.add_argument("--output", default="results/pilot0_judgments.jsonl", help="Path to save pilot judgments")
    parser.add_argument("--stats-out", default="results/pilot_stats.json", help="Path to save pilot stats")
    parser.add_argument("--n-items", type=int, default=20, help="Number of pilot items")
    parser.add_argument("--stage", default="pilot0", help="Stage tag (pilot0)")
    parser.add_argument("--dry-run", action="store_true", help="Select items and print plan without API calls")
    parser.add_argument(
        "--print-prompt-examples",
        action="store_true",
        help="Print prompt_sha1 and FULL rendered system + user message for q002__faithful_concise",
    )
    args = parser.parse_args()

    asyncio.run(
        run_pilot(
            config_path=args.config,
            items_path=args.items,
            results_path=args.output,
            stats_path=args.stats_out,
            n_items=args.n_items,
            stage=args.stage,
            dry_run=args.dry_run,
            print_examples=args.print_prompt_examples,
        )
    )


if __name__ == "__main__":
    main()
