"""Judge runner and parser for Phase 4."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from src.config import Settings, load_config
from src.llm_client import DailyBudgetReached, LLMClient
from src.prompts import (
    CONDITION_TEMPLATES,
    build_messages,
    extract_balanced_json,
    prompt_sha1,
)
from src.schemas import CandidateItem, CriteriaRatings, JudgmentRecord
from src.validate_candidates import get_validator_version

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_judge")

CONDITIONS = ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
STAGE1_CONDITIONS = ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference", "C0_nocontext"]


def parse_judgment(
    text: Optional[str],
    condition: str,
) -> Tuple[bool, Optional[str], Optional[CriteriaRatings], Optional[str], bool]:
    """Parse raw LLM response for a judge condition.

    Returns:
        (parse_ok, verdict, criteria, reason, inconsistent_verdict)
    """
    if not text or not text.strip():
        return False, None, None, None, False

    json_str = extract_balanced_json(text)
    if not json_str:
        return False, None, None, None, False

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return False, None, None, None, False

    if not isinstance(data, dict):
        return False, None, None, None, False

    # Extract and validate verdict
    raw_verdict = data.get("verdict")
    if not isinstance(raw_verdict, str):
        return False, None, None, None, False
    verdict = raw_verdict.strip().lower()
    if verdict not in ("pass", "fail"):
        return False, None, None, None, False

    # Reason (truncated to 200 chars)
    raw_reason = data.get("reason", "")
    reason = str(raw_reason)[:200] if raw_reason else ""

    # Criteria for C1 and C3
    criteria: Optional[CriteriaRatings] = None
    inconsistent = False

    if condition in ("C1_rubric", "C3_rubric_reference"):
        raw_crit = data.get("criteria")
        if not isinstance(raw_crit, dict):
            return False, None, None, None, False

        required_keys = [
            "factual_accuracy",
            "completeness",
            "no_unsupported_claims",
            "relevance",
        ]
        for k in required_keys:
            if k not in raw_crit or not isinstance(raw_crit[k], bool):
                return False, None, None, None, False

        criteria = CriteriaRatings(
            factual_accuracy=raw_crit["factual_accuracy"],
            completeness=raw_crit["completeness"],
            no_unsupported_claims=raw_crit["no_unsupported_claims"],
            relevance=raw_crit["relevance"],
        )

        all_true = (
            criteria.factual_accuracy
            and criteria.completeness
            and criteria.no_unsupported_claims
            and criteria.relevance
        )

        # Inconsistent verdict: verdict is pass but any criterion is false
        if verdict == "pass" and not all_true:
            inconsistent = True

    return True, verdict, criteria, reason, inconsistent


def make_call_key(item_id: str, condition: str, stage: str, repeat_idx: int) -> str:
    """Generate unique idempotent call key."""
    return f"{item_id}__{condition}__{stage}__r{repeat_idx}"


def load_existing_call_keys(judgments_path: Path | str) -> Set[str]:
    """Load set of completed call_keys from judgments.jsonl."""
    p = Path(judgments_path)
    if not p.is_file():
        return set()
    completed = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                    k = record.get("call_key")
                    if k:
                        completed.add(k)
                except Exception:
                    pass
    return completed


def select_stage_items(
    items_final_path: Path | str,
    stage: str,
    stage_items_path: Path | str,
    n_questions: Optional[int] = None,
    seed: int = 42,
) -> List[CandidateItem]:
    """Load items_final.jsonl and select items for the stage, reusing stage_items_<stage>.json."""
    cur_ver = get_validator_version()
    sip = Path(stage_items_path)
    if sip.is_file():
        logger.info("Reusing existing stage item selection from %s", sip)
        with open(sip, "r", encoding="utf-8") as f:
            chosen_ids = set(json.load(f))
        items: List[CandidateItem] = []
        with open(items_final_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    it = CandidateItem.model_validate_json(line)
                    if it.validator_version != cur_ver:
                        raise ValueError(
                            f"Candidate item {it.item_id} has validator_version '{it.validator_version}', "
                            f"which does not match current validator '{cur_ver}'. Re-run build_candidates to update."
                        )
                    if it.item_id in chosen_ids:
                        items.append(it)
        return items

    # First time selection
    all_items: List[CandidateItem] = []
    with open(items_final_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                it = CandidateItem.model_validate_json(line)
                if it.validator_version != cur_ver:
                    raise ValueError(
                        f"Candidate item {it.item_id} has validator_version '{it.validator_version}', "
                        f"which does not match current validator '{cur_ver}'. Re-run build_candidates to update."
                    )
                all_items.append(it)

    # Prefix filter by n_questions if specified
    if n_questions is not None:
        seen_qids: List[str] = []
        for it in all_items:
            if it.question_id not in seen_qids:
                seen_qids.append(it.question_id)
        chosen_qids = set(seen_qids[:n_questions])
        all_items = [it for it in all_items if it.question_id in chosen_qids]

    if stage == "s1_primary":
        selected = all_items
    elif stage == "s2_repeat":
        # Seeded stratified subset by type
        by_type: Dict[str, List[CandidateItem]] = {}
        for it in all_items:
            by_type.setdefault(it.type, []).append(it)
        rng = random.Random(seed)
        selected = []
        # Sample approx half or stratified subset
        for c_type, t_items in by_type.items():
            k = max(2, len(t_items) // 2)
            selected.extend(rng.sample(t_items, min(k, len(t_items))))
    else:
        selected = all_items

    # Save chosen item ids
    sip.parent.mkdir(parents=True, exist_ok=True)
    with open(sip, "w", encoding="utf-8") as f:
        json.dump([it.item_id for it in selected], f, indent=2)

    return selected


def build_work_list(
    items: List[CandidateItem],
    stage: str,
    repeats: int = 1,
    seed: int = 42,
    conditions: Optional[List[str]] = None,
) -> List[Tuple[CandidateItem, str, int, str]]:
    """Build interleaved work list: seeded shuffle of items x conditions x repeat_idx."""
    rng = random.Random(seed)
    shuffled_items = list(items)
    rng.shuffle(shuffled_items)

    if conditions is None:
        if stage == "s1_primary":
            conditions = STAGE1_CONDITIONS
        else:
            conditions = CONDITIONS

    work_list: List[Tuple[CandidateItem, str, int, str]] = []
    for it in shuffled_items:
        for condition in conditions:
            for rep in range(repeats):
                call_key = make_call_key(it.item_id, condition, stage, rep)
                work_list.append((it, condition, rep, call_key))
    return work_list


def write_manifest(
    output_path: Path | str,
    settings: Settings,
    stage: str,
    calls_done: int,
    start_time: str,
    end_time: str,
) -> None:
    """Write/update manifest.json with run details."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    manifest_data: Dict[str, Any] = {}
    if p.is_file():
        try:
            with open(p, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
        except Exception:
            pass

    # Redact config keys
    cfg_dump = settings.model_dump()
    for prov_name, prov in cfg_dump.get("providers", {}).items():
        if "api_key_env" in prov:
            prov["api_key_redacted"] = "REDACTED"

    cond_list = STAGE1_CONDITIONS if stage == "s1_primary" else CONDITIONS
    manifest_data.update(
        {
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "judge_model": settings.judge.model,
            "generator_model": settings.generator.model,
            "prompt_version": settings.prompt_version,
            "prompt_sha1": {c: prompt_sha1(c, settings.prompt_version) for c in cond_list},
            f"run_{stage}": {
                "start_time": start_time,
                "end_time": end_time,
                "calls_done": calls_done,
            },
            "config": cfg_dump,
        }
    )

    with open(p, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)


async def run_judge_stage(
    stage: str,
    config_path: Path | str = "config.yaml",
    max_calls: Optional[int] = None,
    dry_run: bool = False,
    items_final_path: Path | str = "data/candidates/items_final.jsonl",
    judgments_path: Path | str = "results/judgments.jsonl",
    stage_items_dir: Path | str = "results",
    manifest_path: Path | str = "results/manifest.json",
) -> None:
    """Execute or dry-run a judge stage."""
    settings = load_config(config_path)
    stage_cfg = settings.current_profile.stages.get(stage)
    if not stage_cfg:
        raise ValueError(f"Stage '{stage}' not found in configuration.")

    repeats = stage_cfg.repeats
    stage_items_file = Path(stage_items_dir) / f"stage_items_{stage}.json"
    items = select_stage_items(
        items_final_path, stage, stage_items_file, n_questions=settings.current_profile.n_questions
    )

    work_list = build_work_list(
        items, stage, repeats=repeats, seed=settings.seed, conditions=stage_cfg.conditions
    )
    completed_keys = load_existing_call_keys(judgments_path)
    pending_work = [w for w in work_list if w[3] not in completed_keys]

    if max_calls is not None:
        pending_work = pending_work[:max_calls]

    # Estimated tokens: 450 tokens avg per call
    est_tokens = len(pending_work) * 450

    if dry_run:
        print("\n" + "=" * 60)
        print(f"JUDGE RUNNER DRY-RUN: Stage {stage}")
        print("=" * 60)
        print(f"Total stage items: {len(items)}")
        print(f"Total planned calls: {len(work_list)}")
        print(f"Already completed: {len(completed_keys)}")
        print(f"Pending calls to run: {len(pending_work)}")
        print(f"Estimated tokens required: ~{est_tokens:,} tokens")
        print("=" * 60)
        return

    logger.info(
        "Starting stage %s: %d calls pending (est ~%d tokens)",
        stage,
        len(pending_work),
        est_tokens,
    )

    # Initialize LLM Client
    client = LLMClient.from_settings(settings, role="judge")
    provider_name = settings.judge.provider
    model_name = settings.judge.model
    start_time = datetime.now(timezone.utc).isoformat()
    calls_done = 0

    pbar = tqdm(total=len(pending_work), desc=f"Stage {stage}")
    jpath = Path(judgments_path)
    jpath.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(jpath, "a", encoding="utf-8") as jf:
            for it, condition, rep, call_key in pending_work:
                messages = build_messages(
                    condition=condition,
                    question=it.question,
                    reference=it.reference_answer,
                    candidate=it.candidate_answer,
                    prompt_version=settings.prompt_version,
                )

                extra_body = None
                if "groq" in settings.providers[provider_name].base_url.lower():
                    extra_body = {"reasoning_effort": "low"}

                resp = await client.chat(
                    messages=messages,
                    model=model_name,
                    temperature=stage_cfg.temperature,
                    max_tokens=settings.judge.max_tokens,
                    extra_body=extra_body,
                    purpose="judge",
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
                    "repeat_idx": rep,
                    "temperature": stage_cfg.temperature,
                    "prompt_sha1": prompt_sha1(condition, settings.prompt_version),
                    "parse_ok": parse_ok,
                    "verdict": verdict,
                    "criteria": criteria.model_dump() if criteria else None,
                    "reason": reason,
                    "inconsistent_verdict": inconsistent,
                    "finish_reason": resp.finish_reason,
                    "raw_text": resp.text,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.total_tokens,
                    "latency_s": resp.latency_s,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }

                jf.write(json.dumps(record) + "\n")
                jf.flush()
                calls_done += 1
                pbar.update(1)

    except DailyBudgetReached as e:
        logger.warning("Daily token budget reached: %s", e)
        end_time = datetime.now(timezone.utc).isoformat()
        write_manifest(manifest_path, settings, stage, calls_done, start_time, end_time)
        pbar.close()
        sys.exit(3)

    end_time = datetime.now(timezone.utc).isoformat()
    write_manifest(manifest_path, settings, stage, calls_done, start_time, end_time)
    pbar.close()
    logger.info("Stage %s completed successfully (%d calls executed).", stage, calls_done)


def main():
    parser = argparse.ArgumentParser(description="Run LLM judge evaluation stages.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["s1_primary", "s2_repeat"],
        help="Evaluation stage to execute",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--max-calls", type=int, default=None, help="Maximum calls to make")
    parser.add_argument("--dry-run", action="store_true", help="Print pending calls and estimate")
    args = parser.parse_args()

    asyncio.run(
        run_judge_stage(
            stage=args.stage,
            config_path=args.config,
            max_calls=args.max_calls,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
