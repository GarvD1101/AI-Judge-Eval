"""Pilot runner for Phase 3 (Section 7.7)."""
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

from src.config import Settings, load_config
from src.llm_client import LLMClient
from src.prompts import (
    CONDITION_TEMPLATES,
    build_messages,
    prompt_sha1,
)
from src.run_judge import parse_judgment
from src.schemas import CandidateItem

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


def select_pilot_items(
    items: List[CandidateItem],
    n_items: int = 20,
    seed: int = 42,
) -> List[CandidateItem]:
    """Select stratified sample of items ensuring each type appears at least twice."""
    by_type: Dict[str, List[CandidateItem]] = {t: [] for t in ALL_TYPES}
    for it in items:
        if it.type in by_type:
            by_type[it.type].append(it)

    rng = random.Random(seed)
    selected: List[CandidateItem] = []

    # First take at least 2 of each type
    for c_type in ALL_TYPES:
        t_items = by_type[c_type]
        if len(t_items) < 2:
            logger.warning("Type %s has fewer than 2 items (%d)", c_type, len(t_items))
            chosen = list(t_items)
        else:
            chosen = rng.sample(t_items, 2)
        selected.extend(chosen)

    # Remaining items up to n_items
    remaining_pool = [it for it in items if it not in selected]
    remaining_needed = n_items - len(selected)
    if remaining_needed > 0 and remaining_pool:
        extra = rng.sample(remaining_pool, min(remaining_needed, len(remaining_pool)))
        selected.extend(extra)

    return selected[:n_items]


async def run_pilot(
    config_path: Path | str = "config.yaml",
    items_path: Path | str = "data/candidates/items_final.jsonl",
    results_path: Path | str = "results/pilot_results.jsonl",
    stats_path: Path | str = "results/pilot_stats.json",
    n_items: int = 20,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run pilot evaluation across all 4 conditions on 20 stratified items."""
    settings = load_config(config_path)
    in_file = Path(items_path)
    if not in_file.is_file():
        raise FileNotFoundError(f"Items final file not found at {in_file}")

    all_items: List[CandidateItem] = []
    with open(in_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_items.append(CandidateItem.model_validate_json(line))

    pilot_items = select_pilot_items(all_items, n_items=n_items, seed=settings.seed)

    print("\n" + "=" * 70)
    print("PILOT JUDGE SETUP (Section 7.7)")
    print("=" * 70)
    print(f"Total available items: {len(all_items)}")
    print(f"Stratified pilot items chosen: {len(pilot_items)}")
    type_counts: Dict[str, int] = {}
    for it in pilot_items:
        type_counts[it.type] = type_counts.get(it.type, 0) + 1
    for t, c in type_counts.items():
        print(f"  - {t:<25}: {c} items")
    print(f"Total calls planned: {len(pilot_items)} items x 4 conditions = {len(pilot_items) * 4} calls")
    print("=" * 70)

    if dry_run:
        print("[DRY-RUN] No API calls made.")
        return {"dry_run": True, "items_selected": len(pilot_items)}

    # Initialize client and run calls
    client = LLMClient(settings)
    provider_name = settings.judge.provider
    model_name = settings.judge.model
    records: List[Dict[str, Any]] = []

    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", encoding="utf-8") as rf:
        for it in pilot_items:
            for condition in CONDITIONS:
                messages = build_messages(
                    condition=condition,
                    question=it.question,
                    reference=it.reference_answer,
                    candidate=it.candidate_answer,
                )

                extra_body = None
                if "groq" in settings.providers[provider_name].base_url.lower():
                    extra_body = {"reasoning_effort": "low"}

                resp = await client.create_completion(
                    provider_name=provider_name,
                    model=model_name,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=settings.judge.max_tokens,
                    extra_body=extra_body,
                )

                parse_ok, verdict, criteria, reason, inconsistent = parse_judgment(
                    resp.text, condition
                )

                record = {
                    "item_id": it.item_id,
                    "question_id": it.question_id,
                    "type": it.type,
                    "label_pass": it.label_pass,
                    "condition": condition,
                    "prompt_sha1": prompt_sha1(condition),
                    "parse_ok": parse_ok,
                    "verdict": verdict,
                    "criteria": criteria.model_dump() if criteria else None,
                    "reason": reason,
                    "inconsistent_verdict": inconsistent,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.total_tokens,
                    "latency_s": resp.latency_s,
                    "raw_text": resp.text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                rf.write(json.dumps(record) + "\n")
                records.append(record)

    # Compute summary report
    stats = compute_pilot_report(records)
    with open(stats_path, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)

    return stats


def compute_pilot_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute and print pilot evaluation statistics."""
    by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for r in records:
        by_cond[r["condition"]].append(r)

    report: Dict[str, Any] = {}

    print("\n" + "=" * 70)
    print("PILOT EVALUATION REPORT (Section 7.7)")
    print("=" * 70)
    print(f"{'Condition':<22} {'Calls':<6} {'Parse %':<9} {'Mean P_Tok':<12} {'Mean C_Tok':<12} {'Mean Lat(s)':<11}")
    print("-" * 70)

    for cond in CONDITIONS:
        cond_records = by_cond[cond]
        n_calls = len(cond_records)
        parse_success = sum(1 for r in cond_records if r["parse_ok"])
        parse_rate = (parse_success / n_calls * 100) if n_calls > 0 else 0.0
        mean_prompt_tok = sum(r["prompt_tokens"] for r in cond_records) / n_calls if n_calls > 0 else 0
        mean_comp_tok = sum(r["completion_tokens"] for r in cond_records) / n_calls if n_calls > 0 else 0
        mean_lat = sum(r["latency_s"] for r in cond_records) / n_calls if n_calls > 0 else 0

        print(f"{cond:<22} {n_calls:<6} {parse_rate:<8.1f}% {mean_prompt_tok:<12.1f} {mean_comp_tok:<12.1f} {mean_lat:<11.2f}")

        report[cond] = {
            "calls": n_calls,
            "parse_rate": parse_rate,
            "mean_prompt_tokens": mean_prompt_tok,
            "mean_completion_tokens": mean_comp_tok,
            "mean_total_tokens": mean_prompt_tok + mean_comp_tok,
            "mean_latency_s": mean_lat,
        }

    # Print table of verdict by type by condition
    print("\n--- Verdict Table: Passed / Total by Type and Condition ---")
    all_types = sorted(list({r["type"] for r in records}))
    header = f"{'Type':<25} " + " ".join([f"{c:<10}" for c in CONDITIONS])
    print(header)
    print("-" * len(header))
    for t in all_types:
        row = f"{t:<25} "
        for cond in CONDITIONS:
            matched = [r for r in by_cond[cond] if r["type"] == t]
            passed = sum(1 for r in matched if r.get("verdict") == "pass")
            row += f"{passed}/{len(matched):<8} "
        print(row)

    return report


def main():
    parser = argparse.ArgumentParser(description="Pilot judge evaluation runner.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--items", default="data/candidates/items_final.jsonl", help="Path to items_final.jsonl")
    parser.add_argument("--output", default="results/pilot_results.jsonl", help="Path to save pilot results")
    parser.add_argument("--stats-out", default="results/pilot_stats.json", help="Path to save pilot stats")
    parser.add_argument("--n-items", type=int, default=20, help="Number of pilot items")
    parser.add_argument("--dry-run", action="store_true", help="Select items and print plan without API calls")
    args = parser.parse_args()

    asyncio.run(
        run_pilot(
            config_path=args.config,
            items_path=args.items,
            results_path=args.output,
            stats_path=args.stats_out,
            n_items=args.n_items,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
