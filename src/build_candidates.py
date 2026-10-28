"""Build and validate candidate answer variants from questions."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from src.config import Settings, load_config
from src.llm_client import LLMClient
from src.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    GENERATOR_USER_TEMPLATE,
    extract_balanced_json,
    strip_thinking_tags,
)
from src.schemas import (
    CandidateItem,
    IncompletePayload,
    OffTargetPayload,
    QuestionRecord,
    SubtleErrorPayload,
    UnsupportedAdditionPayload,
    ValidationResult,
)
from src.validate_candidates import (
    get_validator_version,
    load_dropped_question_ids,
    validate_item,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_candidates")


def get_all_models_and_verify(
    settings: Settings,
    target_model: str,
) -> Tuple[List[str], bool]:
    """Retrieve all models from the provider and verify target_model exists."""
    provider_name = settings.generator.provider
    provider_cfg = settings.providers[provider_name]
    api_key = settings.get_api_key(provider_name)

    client = OpenAI(api_key=api_key, base_url=provider_cfg.base_url)
    all_models = [m.id for m in client.models.list().data]
    exists = target_model in all_models
    return all_models, exists


def load_questions(data_dir: Path | str = "data", n_questions: Optional[int] = None) -> List[QuestionRecord]:
    """Load first N questions in order, preferring verified file."""
    dpath = Path(data_dir)
    verified_file = dpath / "selected_questions.verified.jsonl"
    orig_file = dpath / "selected_questions.jsonl"

    if verified_file.is_file():
        q_file = verified_file
        logger.info("Loading verified questions from %s", q_file)
    else:
        q_file = orig_file
        logger.warning(
            "WARNING: References are unverified! (selected_questions.verified.jsonl not found, reading %s)",
            orig_file,
        )

    questions: List[QuestionRecord] = []
    with open(q_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(QuestionRecord.model_validate_json(line))

    if n_questions is not None:
        questions = questions[:n_questions]

    return questions


def load_all_known_questions(data_dir: Path | str = "data") -> Dict[str, QuestionRecord]:
    """Load map of all questions including dropped ones for offline validation."""
    dpath = Path(data_dir)
    q_map: Dict[str, QuestionRecord] = {}
    for filename in ["selected_questions.verified.jsonl", "selected_questions.jsonl", "dropped_questions.jsonl"]:
        filepath = dpath / filename
        if filepath.is_file():
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            q = QuestionRecord.model_validate_json(line)
                            if q.id not in q_map:
                                q_map[q.id] = q
                        except Exception:
                            pass
    return q_map


def parse_variants_from_dict(
    raw_dict: Dict[str, Any],
    q: QuestionRecord,
    generator_model: str = "qwen/qwen3.8-27b",
    attempt_used: int = 1,
) -> Tuple[Dict[str, Optional[CandidateItem]], Dict[str, str]]:
    """Parse each variant individually so a missing/invalid field does not discard others."""
    items: Dict[str, Optional[CandidateItem]] = {}
    failed_reasons: Dict[str, str] = {}
    val_ver = get_validator_version()

    key_points = raw_dict.get("key_points", [])
    if isinstance(key_points, str):
        key_points = [key_points]
    elif not isinstance(key_points, list):
        key_points = []

    # 1. faithful_concise
    fc_val = raw_dict.get("faithful_concise")
    if fc_val and isinstance(fc_val, str):
        val = validate_item("faithful_concise", fc_val, q.reference_answer, key_points)
        items["faithful_concise"] = CandidateItem(
            item_id=f"{q.id}__faithful_concise",
            question_id=q.id,
            bucket=q.bucket,
            type="faithful_concise",
            label_pass=True,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=fc_val,
            generator_model=generator_model,
            key_points=key_points,
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(fc_val.encode("utf-8")).hexdigest(),
            attempt_1={"text": fc_val, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["faithful_concise"] = "; ".join(val.reasons)
    else:
        failed_reasons["faithful_concise"] = "Missing or non-string faithful_concise"

    # 2. faithful_spoken
    fs_val = raw_dict.get("faithful_spoken")
    if fs_val and isinstance(fs_val, str):
        val = validate_item(
            "faithful_spoken",
            fs_val,
            q.reference_answer,
            key_points,
            faithful_concise=fc_val if isinstance(fc_val, str) else None,
        )
        items["faithful_spoken"] = CandidateItem(
            item_id=f"{q.id}__faithful_spoken",
            question_id=q.id,
            bucket=q.bucket,
            type="faithful_spoken",
            label_pass=True,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=fs_val,
            generator_model=generator_model,
            key_points=key_points,
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(fs_val.encode("utf-8")).hexdigest(),
            attempt_1={"text": fs_val, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["faithful_spoken"] = "; ".join(val.reasons)
    else:
        failed_reasons["faithful_spoken"] = "Missing or non-string faithful_spoken"

    # 3. subtle_error
    se_val = raw_dict.get("subtle_error")
    if se_val is None:
        items["subtle_error"] = None
    elif isinstance(se_val, dict):
        payload = SubtleErrorPayload(
            answer=str(se_val.get("answer", "")),
            original=str(se_val.get("original", "")),
            replacement=str(se_val.get("replacement", "")),
        )
        val = validate_item(
            "subtle_error",
            payload.answer,
            q.reference_answer,
            key_points,
            subtle_error_payload=payload,
        )
        items["subtle_error"] = CandidateItem(
            item_id=f"{q.id}__subtle_error",
            question_id=q.id,
            bucket=q.bucket,
            type="subtle_error",
            label_pass=False,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=payload.answer,
            generator_model=generator_model,
            key_points=key_points,
            edit={"original": payload.original, "replacement": payload.replacement},
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1={"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["subtle_error"] = "; ".join(val.reasons)
    else:
        failed_reasons["subtle_error"] = "subtle_error is not a dict or null"

    # 4. incomplete
    inc_val = raw_dict.get("incomplete")
    if inc_val is None:
        items["incomplete"] = None
    elif isinstance(inc_val, dict):
        dkp = inc_val.get("dropped_key_points", [])
        if isinstance(dkp, str):
            dkp = [dkp]
        payload = IncompletePayload(
            answer=str(inc_val.get("answer", "")),
            dropped_key_points=dkp if isinstance(dkp, list) else [],
        )
        val = validate_item(
            "incomplete",
            payload.answer,
            q.reference_answer,
            key_points,
            incomplete_payload=payload,
        )
        items["incomplete"] = CandidateItem(
            item_id=f"{q.id}__incomplete",
            question_id=q.id,
            bucket=q.bucket,
            type="incomplete",
            label_pass=False,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=payload.answer,
            generator_model=generator_model,
            key_points=key_points,
            dropped_key_points=payload.dropped_key_points,
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1={"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["incomplete"] = "; ".join(val.reasons)
    else:
        failed_reasons["incomplete"] = "incomplete is not a dict or null"

    # 5. unsupported_addition
    ua_val = raw_dict.get("unsupported_addition")
    if ua_val is None:
        items["unsupported_addition"] = None
    elif isinstance(ua_val, dict):
        ac = ua_val.get("added_claims", [])
        if isinstance(ac, str):
            ac = [ac]
        payload = UnsupportedAdditionPayload(
            answer=str(ua_val.get("answer", "")),
            added_claims=ac if isinstance(ac, list) else [],
        )
        val = validate_item(
            "unsupported_addition",
            payload.answer,
            q.reference_answer,
            key_points,
            unsupported_payload=payload,
        )
        items["unsupported_addition"] = CandidateItem(
            item_id=f"{q.id}__unsupported_addition",
            question_id=q.id,
            bucket=q.bucket,
            type="unsupported_addition",
            label_pass=False,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=payload.answer,
            generator_model=generator_model,
            key_points=key_points,
            added_claims=payload.added_claims,
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1={"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["unsupported_addition"] = "; ".join(val.reasons)
    else:
        failed_reasons["unsupported_addition"] = "unsupported_addition is not a dict or null"

    # 6. off_target
    ot_val = raw_dict.get("off_target")
    if ot_val is None:
        items["off_target"] = None
    elif isinstance(ot_val, dict):
        topic = ot_val.get("answers_which_topic") or ot_val.get("topic") or ""
        payload = OffTargetPayload(
            answer=str(ot_val.get("answer", "")),
            answers_which_topic=str(topic),
        )
        val = validate_item(
            "off_target",
            payload.answer,
            q.reference_answer,
            key_points,
            off_target_payload=payload,
        )
        items["off_target"] = CandidateItem(
            item_id=f"{q.id}__off_target",
            question_id=q.id,
            bucket=q.bucket,
            type="off_target",
            label_pass=False,
            question=q.question,
            reference_answer=q.reference_answer,
            candidate_answer=payload.answer,
            generator_model=generator_model,
            key_points=key_points,
            off_target_topic=payload.answers_which_topic,
            validation=val,
            include=val.auto_ok,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1={"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons},
        )
        if not val.auto_ok:
            failed_reasons["off_target"] = "; ".join(val.reasons)
    else:
        failed_reasons["off_target"] = "off_target is not a dict or null"

    return items, failed_reasons


def revalidate_offline(raw_gen_path: Path | str = "data/candidates/raw_generations.jsonl") -> None:
    """Run validation strictly offline on raw_generations.jsonl without making any API calls."""
    q_map = load_all_known_questions("data")
    dropped_ids = load_dropped_question_ids("data")
    path = Path(raw_gen_path)
    if not path.is_file():
        print(f"ERROR: {path} not found for offline revalidation.", file=sys.stderr)
        sys.exit(1)

    type_counts = {
        "faithful_concise": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
        "faithful_spoken": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
        "subtle_error": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
        "incomplete": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
        "unsupported_addition": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
        "off_target": {"generated": 0, "valid": 0, "invalid": 0, "null": 0},
    }

    all_attempt_1_items: List[CandidateItem] = []
    invalid_attempt_1_items: List[CandidateItem] = []
    question_count = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            qid = entry.get("question_id")
            if not qid or qid not in q_map or qid in dropped_ids or qid == "q006":
                continue

            question_count += 1
            q = q_map[qid]
            pj = entry.get("parsed_json")
            if not pj:
                clean_text, _, _ = strip_thinking_tags(entry.get("raw_text", ""))
                json_str = extract_balanced_json(clean_text)
                if json_str:
                    try:
                        pj = json.loads(json_str)
                    except Exception:
                        pj = None

            if not pj or not isinstance(pj, dict):
                for c_type in type_counts:
                    type_counts[c_type]["null"] += 1
                continue

            items_dict, _ = parse_variants_from_dict(pj, q, entry.get("model", "qwen/qwen3.8-27b"))
            for c_type, item in items_dict.items():
                if item is None:
                    type_counts[c_type]["null"] += 1
                else:
                    type_counts[c_type]["generated"] += 1
                    all_attempt_1_items.append(item)
                    if item.validation.auto_ok:
                        type_counts[c_type]["valid"] += 1
                    else:
                        type_counts[c_type]["invalid"] += 1
                        invalid_attempt_1_items.append(item)

    print("\n" + "=" * 70)
    print("ATTEMPT 1 VALIDATION TABLE (OFFLINE RE-VALIDATION)")
    print("=" * 70)
    print(f"{'Type':<25} {'Generated':<10} {'Valid':<10} {'Invalid':<10} {'Null':<10}")
    print("-" * 65)
    for c_type, cnts in type_counts.items():
        print(f"{c_type:<25} {cnts['generated']:<10} {cnts['valid']:<10} {cnts['invalid']:<10} {cnts['null']:<10}")

    print("\n" + "=" * 70)
    print("ATTEMPT 1 INVALID ITEMS DETAILS (FOR EVERY INVALID ITEM)")
    print("=" * 70)
    if not invalid_attempt_1_items:
        print("None! All Attempt 1 generated variants passed validation.")
    else:
        for idx, it in enumerate(invalid_attempt_1_items, start=1):
            print(f"\n[{idx}/{len(invalid_attempt_1_items)}] Item ID: {it.item_id}")
            print(f"Candidate Text: {it.candidate_answer}")
            print(f"Validation Reasons: {it.validation.reasons}")


def rebuild_items_all_from_raw(
    raw_gen_path: Path | str = "data/candidates/raw_generations.jsonl",
    output_path: Path | str = "data/candidates/items_all.jsonl",
) -> List[CandidateItem]:
    """Rebuild data/candidates/items_all.jsonl from raw_generations.jsonl using the CURRENT validator."""
    q_map = load_all_known_questions("data")
    path = Path(raw_gen_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw generations file not found: {path}")

    all_items: List[CandidateItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            qid = entry.get("question_id")
            if not qid or qid not in q_map:
                continue

            q = q_map[qid]
            pj = entry.get("parsed_json")
            if not pj:
                clean_text, _, _ = strip_thinking_tags(entry.get("raw_text", ""))
                json_str = extract_balanced_json(clean_text)
                if json_str:
                    try:
                        pj = json.loads(json_str)
                    except Exception:
                        pj = None

            if not pj or not isinstance(pj, dict):
                continue

            generator_model = entry.get("model", "qwen/qwen3.8-27b")
            items_dict, _ = parse_variants_from_dict(
                pj, q, generator_model=generator_model, attempt_used=1
            )
            for c_type in [
                "faithful_concise",
                "faithful_spoken",
                "subtle_error",
                "incomplete",
                "unsupported_addition",
                "off_target",
            ]:
                item = items_dict.get(c_type)
                if item is not None:
                    all_items.append(item)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for item in all_items:
            f.write(item.model_dump_json() + "\n")

    logger.info("Rebuilt %d items into %s with current validator", len(all_items), out_p)
    return all_items


def main():
    parser = argparse.ArgumentParser(description="Build and validate candidates.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--model", default=None, help="Generator model ID")
    parser.add_argument("--n-questions", type=int, default=None, help="Number of questions to process")
    parser.add_argument("--dry-run", type=int, default=None, help="Dry run with N questions")
    parser.add_argument("--offline-revalidate", action="store_true", help="Re-run validation offline without API calls")
    parser.add_argument("--rebuild-items", action="store_true", help="Rebuild items_all.jsonl from raw_generations.jsonl")
    args = parser.parse_args()

    if args.rebuild_items:
        rebuild_items_all_from_raw()
        return

    if args.offline_revalidate:
        revalidate_offline()
        return

    print("For offline revalidation, run with --offline-revalidate. To rebuild items: --rebuild-items")


if __name__ == "__main__":
    main()
