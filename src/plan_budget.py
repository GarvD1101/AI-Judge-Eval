"""Budget and schedule planner for LLM judge evaluation (Section 7.8)."""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.config import Settings, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("plan_budget")

# Default spec token estimates if pilot stats not yet available (Section 9)
DEFAULT_CONDITION_TOKENS = {
    "C0_bare": 280,              # ~220 prompt + ~60 completion
    "C1_rubric": 540,            # ~480 prompt + ~60 completion
    "C2_reference": 380,         # ~320 prompt + ~60 completion
    "C3_rubric_reference": 660,  # ~600 prompt + ~60 completion
}


def load_token_stats(pilot_stats_path: Path | str = "results/pilot_stats.json") -> Dict[str, float]:
    """Load measured tokens per condition from pilot_stats.json or fallback to defaults."""
    p = Path(pilot_stats_path)
    if p.is_file():
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            stats: Dict[str, float] = {}
            for cond, vals in data.items():
                if isinstance(vals, dict) and "mean_total_tokens" in vals:
                    stats[cond] = vals["mean_total_tokens"]
            if stats:
                logger.info("Loaded measured tokens from pilot stats: %s", stats)
                return stats
        except Exception as e:
            logger.warning("Failed to read pilot stats (%s), using defaults.", e)

    return {k: float(v) for k, v in DEFAULT_CONDITION_TOKENS.items()}


def estimate_items_count(
    items_path: Path | str = "data/candidates/items_final.jsonl",
    n_questions: int = 36,
) -> int:
    """Determine or estimate number of candidate items for evaluation."""
    for p in [items_path, "data/candidates/items_all.jsonl"]:
        path = Path(p)
        if path.is_file():
            count = 0
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
            if count > 0:
                return count

    # Approx 5.7 valid items per question across 6 types
    return int(n_questions * 5.7)


def generate_budget_plan(
    config_path: Path | str = "config.yaml",
    pilot_stats_path: Path | str = "results/pilot_stats.json",
    target_days: int = 4,
) -> str:
    """Generate plain-text budget and schedule plan."""
    settings = load_config(config_path)
    profile = settings.active_profile
    token_stats = load_token_stats(pilot_stats_path)
    mean_token_per_call = sum(token_stats.values()) / len(token_stats)

    provider_name = settings.judge.provider
    limits = settings.judge.limits
    daily_budget = limits.daily_token_budget
    tpm = limits.tpm
    rpm = limits.rpm

    n_questions = settings.current_profile.n_questions
    n_items = estimate_items_count(n_questions=n_questions)

    # Stage 1: s1_primary (1 call per condition per item)
    s1_calls = n_items * 4
    s1_tokens = int(s1_calls * mean_token_per_call)
    s1_days = s1_tokens / daily_budget

    # Stage 2: s2_repeat (subset of items x 4 conditions x repeats)
    # Typically 50% subset with 3 repeats (as per Section 9 and s2_repeat config)
    s2_repeats = (
        settings.current_profile.stages["s2_repeat"].repeats
        if "s2_repeat" in settings.current_profile.stages
        else 3
    )
    s2_items = max(20, n_items // 2)
    s2_calls = s2_items * 4 * s2_repeats
    s2_tokens = int(s2_calls * mean_token_per_call)
    s2_days = s2_tokens / daily_budget

    total_calls = s1_calls + s2_calls
    total_tokens = s1_tokens + s2_tokens
    total_days = math.ceil(total_tokens / daily_budget)

    # Max calls per day given daily budget
    max_calls_per_day = int(daily_budget / mean_token_per_call)

    lines = []
    lines.append("=" * 72)
    lines.append("BUDGET AND EXECUTION PLAN (Section 7.8)")
    lines.append("=" * 72)
    lines.append(f"Active Profile:           {profile}")
    lines.append(f"Judge Model:              {settings.judge.model} ({provider_name})")
    lines.append(f"Daily Token Budget:       {daily_budget:,} tokens / day")
    lines.append(f"Rate Limits:              {rpm} RPM, {tpm:,} TPM")
    lines.append(f"Estimated Avg Tokens/Call:{mean_token_per_call:.1f} tokens")
    lines.append(f"Total Evaluated Items:    ~{n_items} items ({n_questions} questions)")
    lines.append("-" * 72)
    lines.append("STAGE BREAKDOWN:")
    lines.append(f"  • Stage 1 (s1_primary, temp 0.0):")
    lines.append(f"      Calls:  {s1_calls:,} calls ({n_items} items × 4 conditions)")
    lines.append(f"      Tokens: ~{s1_tokens:,} tokens ({s1_days:.2f} budget-days)")
    lines.append(f"  • Stage 2 (s2_repeat, temp 0.7):")
    lines.append(f"      Calls:  {s2_calls:,} calls ({s2_items} items × 4 conditions × {s2_repeats} repeats)")
    lines.append(f"      Tokens: ~{s2_tokens:,} tokens ({s2_days:.2f} budget-days)")
    lines.append("-" * 72)
    lines.append(f"TOTAL PROJECTED USAGE:     {total_calls:,} calls, ~{total_tokens:,} tokens")
    lines.append(f"TOTAL DAYS AT DAILY CAP:   {total_days} days (target: {target_days} days)")
    lines.append("-" * 72)

    # Schedule / Exact commands
    lines.append("DAILY EXECUTION SCHEDULE:")
    calls_remaining_s1 = s1_calls
    calls_remaining_s2 = s2_calls

    day = 1
    while calls_remaining_s1 > 0 or calls_remaining_s2 > 0:
        day_budget_calls = max_calls_per_day
        if calls_remaining_s1 > 0:
            c1 = min(calls_remaining_s1, day_budget_calls)
            lines.append(f"  Day {day}:")
            lines.append(f"    python -m src.run_judge --stage s1_primary --max-calls {c1}")
            calls_remaining_s1 -= c1
            day_budget_calls -= c1
            if day_budget_calls > 0 and calls_remaining_s2 > 0:
                c2 = min(calls_remaining_s2, day_budget_calls)
                lines.append(f"    python -m src.run_judge --stage s2_repeat --max-calls {c2}")
                calls_remaining_s2 -= c2
        elif calls_remaining_s2 > 0:
            c2 = min(calls_remaining_s2, day_budget_calls)
            lines.append(f"  Day {day}:")
            lines.append(f"    python -m src.run_judge --stage s2_repeat --max-calls {c2}")
            calls_remaining_s2 -= c2
        day += 1

    lines.append("-" * 72)
    if total_days > target_days:
        alt_s2_items = max(12, int(s2_items * 0.6))
        alt_s2_calls = alt_s2_items * 4 * s2_repeats
        alt_s2_tokens = int(alt_s2_calls * mean_token_per_call)
        alt_total_tokens = s1_tokens + alt_s2_tokens
        alt_days = math.ceil(alt_total_tokens / daily_budget)
        lines.append(f"ALTERNATIVE PLAN (Fits strictly in {alt_days} days):")
        lines.append(f"  Reduce Stage 2 repeat items to {alt_s2_items} items ({alt_s2_calls} calls, ~{alt_s2_tokens:,} tokens)")
        lines.append(f"  Total: ~{alt_total_tokens:,} tokens -> {alt_days} days")
    else:
        lines.append(f"STATUS: Plan fits within human's intended limit of {target_days} days.")
    lines.append("=" * 72)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Budget planner for judge evaluation.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--pilot-stats", default="results/pilot_stats.json", help="Path to pilot_stats.json")
    parser.add_argument("--target-days", type=int, default=4, help="Target number of days")
    args = parser.parse_args()

    plan = generate_budget_plan(
        config_path=args.config,
        pilot_stats_path=args.pilot_stats,
        target_days=args.target_days,
    )
    print(plan)


if __name__ == "__main__":
    main()
