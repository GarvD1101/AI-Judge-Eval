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
    "C0_nocontext": 280,         # ~220 prompt + ~60 completion (v1 system prompt)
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
                if "C0_nocontext" not in stats and "C0_bare" in stats:
                    stats["C0_nocontext"] = stats["C0_bare"]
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
    final_p = Path(items_path)
    if final_p.is_file():
        count = sum(1 for line in open(final_p, "r", encoding="utf-8") if line.strip())
        if count > 0:
            return count

    all_p = Path("data/candidates/items_all.jsonl")
    if all_p.is_file():
        count = sum(1 for line in open(all_p, "r", encoding="utf-8") if line.strip())
        if count >= n_questions * 4:
            return count

    # Spec Section 9 default: about 205 items for 36 questions (~5.7 valid items/question)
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
    plan_safety_factor = getattr(limits, "plan_safety_factor", getattr(settings, "plan_safety_factor", 0.85))
    effective_daily_budget = int(daily_budget * plan_safety_factor)
    tpm = limits.tpm
    rpm = limits.rpm

    n_questions = settings.current_profile.n_questions
    n_items = estimate_items_count(n_questions=n_questions)

    # Stage 1: s1_primary (conditions: C0_bare, C1_rubric, C2_reference, C3_rubric_reference + C0_nocontext)
    s1_cfg = settings.current_profile.stages.get("s1_primary")
    s1_conditions = s1_cfg.conditions if (s1_cfg and s1_cfg.conditions) else [
        "C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference", "C0_nocontext"
    ]
    s1_calls = n_items * len(s1_conditions)
    s1_tokens_per_item = sum(token_stats.get(c, DEFAULT_CONDITION_TOKENS.get(c, 400.0)) for c in s1_conditions)
    s1_tokens = int(n_items * s1_tokens_per_item)
    s1_days = s1_tokens / effective_daily_budget

    # Extra C0_nocontext details
    c0_nocontext_calls = n_items if "C0_nocontext" in s1_conditions else 0
    c0_nocontext_tok_avg = token_stats.get("C0_nocontext", token_stats.get("C0_bare", 280.0))
    c0_nocontext_tokens = int(c0_nocontext_calls * c0_nocontext_tok_avg)

    # Stage 2: s2_repeat (conditions: C0..C3 x repeats)
    s2_cfg = settings.current_profile.stages.get("s2_repeat")
    s2_conditions = s2_cfg.conditions if (s2_cfg and s2_cfg.conditions) else [
        "C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"
    ]
    s2_repeats = s2_cfg.repeats if s2_cfg else 2
    if s2_cfg and isinstance(s2_cfg.subset, dict) and "size" in s2_cfg.subset:
        s2_items = min(n_items, int(s2_cfg.subset["size"]))
    else:
        s2_items = max(20, n_items // 2)
    s2_calls = s2_items * len(s2_conditions) * s2_repeats
    s2_tokens_per_item = sum(token_stats.get(c, DEFAULT_CONDITION_TOKENS.get(c, 400.0)) for c in s2_conditions)
    s2_tokens = int(s2_items * s2_tokens_per_item * s2_repeats)
    s2_days = s2_tokens / effective_daily_budget

    total_calls = s1_calls + s2_calls
    total_tokens = s1_tokens + s2_tokens
    total_days = math.ceil(total_tokens / effective_daily_budget)

    # Max calls per day given daily budget
    mean_token_per_call = total_tokens / total_calls if total_calls > 0 else mean_token_per_call
    max_calls_per_day = int(effective_daily_budget / mean_token_per_call)

    lines = []
    lines.append("=" * 72)
    lines.append("BUDGET AND EXECUTION PLAN (Section 7.8)")
    lines.append("=" * 72)
    lines.append(f"Active Profile:           {profile}")
    lines.append(f"Judge Model:              {settings.judge.model} ({provider_name})")
    lines.append(f"Daily Token Budget:       {daily_budget:,} tokens / day (effective: {effective_daily_budget:,} with safety factor {plan_safety_factor})")
    lines.append(f"Rate Limits:              {rpm} RPM, {tpm:,} TPM")
    lines.append(f"Estimated Avg Tokens/Call:{mean_token_per_call:.1f} tokens")
    lines.append(f"Total Evaluated Items:    ~{n_items} items ({n_questions} questions)")
    lines.append("-" * 72)
    lines.append("STAGE BREAKDOWN:")
    lines.append(f"  • Stage 1 (s1_primary, temp 0.0):")
    lines.append(f"      Calls:  {s1_calls:,} calls ({n_items} items × {len(s1_conditions)} conditions: C0..C3 + C0_nocontext)")
    lines.append(f"      Tokens: ~{s1_tokens:,} tokens ({s1_days:.2f} budget-days)")
    if c0_nocontext_calls > 0:
        lines.append(f"      - Extra condition C0_nocontext: {c0_nocontext_calls:,} calls, ~{c0_nocontext_tokens:,} tokens")
    lines.append(f"  • Stage 2 (s2_repeat, temp 0.7):")
    lines.append(f"      Calls:  {s2_calls:,} calls ({s2_items} items × {len(s2_conditions)} conditions × {s2_repeats} repeats)")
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
        alt_days = math.ceil(alt_total_tokens / effective_daily_budget)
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
