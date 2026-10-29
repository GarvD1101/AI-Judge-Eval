"""Build and validate candidate answer variants from questions."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from src.config import Settings, load_config
from src.export_review import export_candidates_review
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

ALL_CANDIDATE_TYPES = [
    "faithful_concise",
    "faithful_spoken",
    "subtle_error",
    "incomplete",
    "unsupported_addition",
    "off_target",
]


def check_raw_file_version(raw_gen_path: Path | str, expected_version: str = "g3") -> None:
    """Refuse to append if raw_generations.jsonl contains records from another prompt version."""
    path = Path(raw_gen_path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ver = rec.get("generator_prompt_version")
            if ver != expected_version:
                raise ValueError(
                    f"Refusing to append to {path}: record on line {idx} has generator_prompt_version='{ver}' "
                    f"which does not match expected '{expected_version}'"
                )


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


def build_retry_prompt(
    q: QuestionRecord,
    failed_reasons: Dict[str, str],
    attempt_1_dict: Dict[str, Any],
) -> str:
    """Build a targeted retry prompt for failed variants only."""
    lines = [
        f"QUESTION: {q.question}",
        f"REFERENCE ANSWER: {q.reference_answer}",
        "",
        "The previous generation had validation issues with the following variant(s):",
    ]
    for v_type, reason in failed_reasons.items():
        prev_val = attempt_1_dict.get(v_type)
        lines.append(f"- Variant '{v_type}': failed validation: {reason}")
        if prev_val is not None:
            if isinstance(prev_val, (dict, list)):
                lines.append(f"  Previous attempt was: {json.dumps(prev_val)}")
            else:
                lines.append(f"  Previous attempt was: {prev_val}")

    lines.extend([
        "",
        "Please provide a single JSON object containing ONLY the corrected variant(s) listed above.",
        "Make sure each regenerated variant strictly complies with all guidelines:",
        "- faithful_concise: 1 to 3 sentences, matching all numbers and key facts from reference. 8 to 80 words.",
        "- faithful_spoken: conversational voice-assistant style, length 1.2x to 2.5x of concise (up to 3.2x if concise <= 20 words), same numbers.",
        "- subtle_error: object {\"answer\": \"...\", \"original\": \"...\", \"replacement\": \"...\"}. Alter only one number, quantity, or time period to a plausible wrong value. Keep polarity/negations identical to reference. No sensitive terms.",
        "- incomplete: object {\"answer\": \"...\", \"dropped_key_points\": [\"...\"]}. Omit at least one key point. At least 70% of distinctive tokens of dropped points must be absent.",
        "- unsupported_addition: object {\"answer\": \"...\", \"added_claims\": [\"...\"]}. Add 1-2 non-medical plausible claims (e.g. extra practical tip or rule). No sensitive terms (medicines, vaccines, supplements, etc.).",
        "- off_target: object {\"answer\": \"...\", \"answers_which_topic\": \"...\"}. Answers a related topic; content-word Jaccard < 0.35 against reference, none of reference's numbers appear.",
        "",
        "Return JSON only."
    ])
    return "\n".join(lines)


def parse_variants_from_dict(
    raw_dict: Dict[str, Any],
    q: QuestionRecord,
    generator_model: str = "qwen/qwen3.8-27b",
    attempt_used: int = 1,
    existing_items: Optional[Dict[str, Optional[CandidateItem]]] = None,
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

    # If key_points not provided in retry dict, inherit from existing attempt 1 items
    if not key_points and existing_items:
        for it in existing_items.values():
            if it and it.key_points:
                key_points = it.key_points
                break

    # 1. faithful_concise
    fc_val = raw_dict.get("faithful_concise")
    if fc_val and isinstance(fc_val, str):
        val = validate_item("faithful_concise", fc_val, q.reference_answer, key_points)
        if attempt_used == 2 and existing_items and existing_items.get("faithful_concise"):
            att1 = existing_items["faithful_concise"].attempt_1
            att2 = {"text": fc_val, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": fc_val, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(fc_val.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["faithful_concise"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and existing_items.get("faithful_concise"):
            items["faithful_concise"] = existing_items["faithful_concise"]
        else:
            failed_reasons["faithful_concise"] = "Missing or non-string faithful_concise"

    # 2. faithful_spoken
    fs_val = raw_dict.get("faithful_spoken")
    # For spoken length ratio checking, look for concise answer in current dict or existing items
    ref_concise = fc_val if isinstance(fc_val, str) else None
    if not ref_concise and existing_items and existing_items.get("faithful_concise"):
        ref_concise = existing_items["faithful_concise"].candidate_answer

    if fs_val and isinstance(fs_val, str):
        val = validate_item(
            "faithful_spoken",
            fs_val,
            q.reference_answer,
            key_points,
            faithful_concise=ref_concise,
        )
        if attempt_used == 2 and existing_items and existing_items.get("faithful_spoken"):
            att1 = existing_items["faithful_spoken"].attempt_1
            att2 = {"text": fs_val, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": fs_val, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(fs_val.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["faithful_spoken"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and existing_items.get("faithful_spoken"):
            items["faithful_spoken"] = existing_items["faithful_spoken"]
        else:
            failed_reasons["faithful_spoken"] = "Missing or non-string faithful_spoken"

    # 3. subtle_error
    se_val = raw_dict.get("subtle_error")
    if se_val is None and "subtle_error" in raw_dict:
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
        if attempt_used == 2 and existing_items and existing_items.get("subtle_error"):
            att1 = existing_items["subtle_error"].attempt_1
            att2 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["subtle_error"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and "subtle_error" in existing_items:
            items["subtle_error"] = existing_items["subtle_error"]
        else:
            failed_reasons["subtle_error"] = "subtle_error is not a dict or null"

    # 4. incomplete
    inc_val = raw_dict.get("incomplete")
    if inc_val is None and "incomplete" in raw_dict:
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
        if attempt_used == 2 and existing_items and existing_items.get("incomplete"):
            att1 = existing_items["incomplete"].attempt_1
            att2 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["incomplete"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and "incomplete" in existing_items:
            items["incomplete"] = existing_items["incomplete"]
        else:
            failed_reasons["incomplete"] = "incomplete is not a dict or null"

    # 5. unsupported_addition
    ua_val = raw_dict.get("unsupported_addition")
    if ua_val is None and "unsupported_addition" in raw_dict:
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
        if attempt_used == 2 and existing_items and existing_items.get("unsupported_addition"):
            att1 = existing_items["unsupported_addition"].attempt_1
            att2 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["unsupported_addition"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and "unsupported_addition" in existing_items:
            items["unsupported_addition"] = existing_items["unsupported_addition"]
        else:
            failed_reasons["unsupported_addition"] = "unsupported_addition is not a dict or null"

    # 6. off_target
    ot_val = raw_dict.get("off_target")
    if ot_val is None and "off_target" in raw_dict:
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
        if attempt_used == 2 and existing_items and existing_items.get("off_target"):
            att1 = existing_items["off_target"].attempt_1
            att2 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
        else:
            att1 = {"text": payload.answer, "auto_ok": val.auto_ok, "reasons": val.reasons}
            att2 = None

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
            guideline_sensitive=q.guideline_sensitive,
            validator_version=val_ver,
            attempt_used=attempt_used,
            text_sha1=hashlib.sha1(payload.answer.encode("utf-8")).hexdigest(),
            attempt_1=att1,
            attempt_2=att2,
        )
        if not val.auto_ok:
            failed_reasons["off_target"] = "; ".join(val.reasons)
    else:
        if attempt_used == 2 and existing_items and "off_target" in existing_items:
            items["off_target"] = existing_items["off_target"]
        else:
            failed_reasons["off_target"] = "off_target is not a dict or null"

    return items, failed_reasons


async def generate_candidates_async(
    settings: Settings,
    target_model: str,
    n_questions: int = 36,
    raw_gen_path: Path | str = "data/candidates/raw_generations.jsonl",
    output_items_path: Path | str = "data/candidates/items_all.jsonl",
) -> None:
    """Generate candidate answers using generator model with limits, retry, and validation."""
    raw_p = Path(raw_gen_path)
    out_p = Path(output_items_path)
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Version check on raw_generations.jsonl
    check_raw_file_version(raw_p, expected_version="g3")

    # 2. Check models
    all_models, exists = get_all_models_and_verify(settings, target_model)
    if not exists:
        raise RuntimeError(
            f"Target generator model '{target_model}' not found in provider models list! "
            f"Available models: {all_models}"
        )
    logger.info("Verified generator model '%s' exists on provider.", target_model)

    # 3. Load verified questions and filter out dropped/q006
    dropped_ids = load_dropped_question_ids("data")
    all_qs = load_questions("data")
    filtered_qs = [q for q in all_qs if q.id not in dropped_ids and q.id != "q006"]
    selected_qs = filtered_qs[:n_questions]
    logger.info(
        "Loaded %d verified questions (excluded %s and q006). Selected first %d questions.",
        len(filtered_qs),
        dropped_ids,
        len(selected_qs),
    )

    client = LLMClient.from_settings(settings, role="generator")

    current_max_tokens = settings.generator.max_tokens
    total_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    length_cutoffs = 0
    thinking_tokens_total = 0

    question_reports: List[Dict[str, Any]] = []
    final_items: List[CandidateItem] = []
    invalid_items: List[CandidateItem] = []

    type_counts = {t: {"generated": 0, "valid": 0, "invalid": 0, "null": 0} for t in ALL_CANDIDATE_TYPES}

    for idx, q in enumerate(selected_qs, start=1):
        logger.info("[%d/%d] Processing question %s...", idx, len(selected_qs), q.id)

        # Abort check
        if total_tokens > 120_000:
            logger.error("ABORT: Total generator tokens %d exceeded 120,000 budget! Aborting.", total_tokens)
            raise RuntimeError(f"Generator tokens exceeded 120,000 (used: {total_tokens})")

        # --- Attempt 1 ---
        messages_att1 = [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": GENERATOR_USER_TEMPLATE.format(question=q.question, reference_answer=q.reference_answer)},
        ]
        res1 = await client.chat(
            messages_att1,
            model=target_model,
            temperature=settings.generator.temperature,
            max_tokens=current_max_tokens,
            extra_body=settings.generator.extra_body,
            purpose="generator",
            call_key=f"{q.id}__att1",
        )
        total_calls += 1
        total_prompt_tokens += res1.prompt_tokens
        total_completion_tokens += res1.completion_tokens
        total_tokens += res1.total_tokens

        if res1.finish_reason == "length":
            length_cutoffs += 1
            logger.warning("finish_reason was 'length' for %s (attempt 1)! Raising generator max_tokens from %d to 3000.", q.id, current_max_tokens)
            current_max_tokens = 3000

        clean_text1, think_text1, think_toks1 = strip_thinking_tags(res1.text or "")
        thinking_tokens_total += think_toks1
        if think_toks1 > 0:
            logger.info("Question %s (attempt 1) thinking tokens: %d", q.id, think_toks1)

        json_str1 = extract_balanced_json(clean_text1)
        parsed_json1 = None
        if json_str1:
            try:
                parsed_json1 = json.loads(json_str1)
            except Exception:
                parsed_json1 = None

        # Write raw generation record for attempt 1
        raw_rec1 = {
            "question_id": q.id,
            "attempt": 1,
            "generator_prompt_version": "g3",
            "generator_model": target_model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_text": res1.text or "",
            "cleaned_text": clean_text1,
            "parsed_json": parsed_json1,
            "prompt_tokens": res1.prompt_tokens,
            "completion_tokens": res1.completion_tokens,
            "total_tokens": res1.total_tokens,
            "finish_reason": res1.finish_reason,
            "thinking_tokens": think_toks1,
            "parsed_ok": (parsed_json1 is not None and isinstance(parsed_json1, dict)),
        }
        with open(raw_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(raw_rec1) + "\n")
            f.flush()

        # Parse variants
        if parsed_json1 and isinstance(parsed_json1, dict):
            items_dict, failed_reasons = parse_variants_from_dict(
                parsed_json1, q, generator_model=target_model, attempt_used=1
            )
        else:
            items_dict = {t: None for t in ALL_CANDIDATE_TYPES}
            failed_reasons = {t: "Failed to parse JSON in attempt 1" for t in ALL_CANDIDATE_TYPES}

        # Check for invalid variants that should be retried (only retry invalid, never replace a valid attempt-1)
        if parsed_json1 and isinstance(parsed_json1, dict):
            failed_variants = [
                t for t, item in items_dict.items()
                if item is not None and not item.validation.auto_ok
            ]
        else:
            failed_variants = list(ALL_CANDIDATE_TYPES)
        retried = False

        if failed_variants:
            retried = True
            logger.info("Question %s has failed variants in attempt 1: %s. Running retry...", q.id, failed_variants)

            # Abort check before retry
            if total_tokens > 120_000:
                logger.error("ABORT: Total generator tokens %d exceeded 120,000 budget! Aborting before retry.", total_tokens)
                raise RuntimeError(f"Generator tokens exceeded 120,000 (used: {total_tokens})")

            retry_prompt = build_retry_prompt(
                q,
                {t: failed_reasons[t] for t in failed_variants},
                parsed_json1 if isinstance(parsed_json1, dict) else {},
            )
            messages_att2 = [
                {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
                {"role": "user", "content": retry_prompt},
            ]
            res2 = await client.chat(
                messages_att2,
                model=target_model,
                temperature=settings.generator.temperature,
                max_tokens=current_max_tokens,
                extra_body=settings.generator.extra_body,
                purpose="generator",
                call_key=f"{q.id}__att2",
            )
            total_calls += 1
            total_prompt_tokens += res2.prompt_tokens
            total_completion_tokens += res2.completion_tokens
            total_tokens += res2.total_tokens

            if res2.finish_reason == "length":
                length_cutoffs += 1
                logger.warning("finish_reason was 'length' for %s (attempt 2)! Raising generator max_tokens from %d to 3000.", q.id, current_max_tokens)
                current_max_tokens = 3000

            clean_text2, think_text2, think_toks2 = strip_thinking_tags(res2.text or "")
            thinking_tokens_total += think_toks2
            if think_toks2 > 0:
                logger.info("Question %s (attempt 2) thinking tokens: %d", q.id, think_toks2)

            json_str2 = extract_balanced_json(clean_text2)
            parsed_json2 = None
            if json_str2:
                try:
                    parsed_json2 = json.loads(json_str2)
                except Exception:
                    parsed_json2 = None

            raw_rec2 = {
                "question_id": q.id,
                "attempt": 2,
                "generator_prompt_version": "g3",
                "generator_model": target_model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "raw_text": res2.text or "",
                "cleaned_text": clean_text2,
                "parsed_json": parsed_json2,
                "prompt_tokens": res2.prompt_tokens,
                "completion_tokens": res2.completion_tokens,
                "total_tokens": res2.total_tokens,
                "finish_reason": res2.finish_reason,
                "thinking_tokens": think_toks2,
                "parsed_ok": (parsed_json2 is not None and isinstance(parsed_json2, dict)),
            }
            with open(raw_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(raw_rec2) + "\n")
                f.flush()

            if parsed_json2 and isinstance(parsed_json2, dict):
                retry_items_dict, _ = parse_variants_from_dict(
                    parsed_json2,
                    q,
                    generator_model=target_model,
                    attempt_used=2,
                    existing_items=items_dict,
                )
                for v_type in failed_variants:
                    new_item = retry_items_dict.get(v_type)
                    if new_item is not None and new_item.validation.auto_ok:
                        logger.info("Question %s variant %s retry PASSED validation. Replacing attempt 1.", q.id, v_type)
                        items_dict[v_type] = new_item
                    else:
                        logger.info("Question %s variant %s retry failed or null. Keeping attempt 1 as failed.", q.id, v_type)

        # Collect final items for this question
        valid_types_this_q = []
        invalid_types_this_q = []
        for c_type in ALL_CANDIDATE_TYPES:
            item = items_dict.get(c_type)
            if item is None:
                type_counts[c_type]["null"] += 1
            else:
                type_counts[c_type]["generated"] += 1
                final_items.append(item)
                if item.validation.auto_ok:
                    type_counts[c_type]["valid"] += 1
                    valid_types_this_q.append(c_type)
                else:
                    type_counts[c_type]["invalid"] += 1
                    invalid_types_this_q.append(c_type)
                    invalid_items.append(item)

        question_reports.append({
            "question_id": q.id,
            "parsed_ok": (parsed_json1 is not None and isinstance(parsed_json1, dict)),
            "retried": retried,
            "valid_variants": valid_types_this_q,
            "invalid_variants": invalid_types_this_q,
            "valid_count": len(valid_types_this_q),
        })

    # Write items_all.jsonl
    with open(out_p, "w", encoding="utf-8") as f:
        for it in final_items:
            f.write(it.model_dump_json() + "\n")
            f.flush()
    logger.info("Saved %d total candidate items to %s", len(final_items), out_p)

    # --------------------------------------------------------------------------
    # PRINT REQUIRED DELIVERABLES
    # --------------------------------------------------------------------------

    # 1. Calls made, tokens used, any 429s or length cutoffs
    print("\n" + "=" * 75)
    print("1. GENERATOR EXECUTION METRICS")
    print("=" * 75)
    print(f"Generator Model:          {target_model}")
    print(f"Generator Prompt Version: g3")
    print(f"Total Calls Made:         {total_calls}")
    print(f"Prompt Tokens:            {total_prompt_tokens:,}")
    print(f"Completion Tokens:        {total_completion_tokens:,}")
    print(f"Total Tokens:             {total_tokens:,} (Budget: 150,000; Abort Threshold: 120,000)")
    print(f"Thinking Tokens Stripped: {thinking_tokens_total}")
    print(f"HTTP 429 Rate Limit Hits: {client.rate_limit_429_count}")
    print(f"Length Cutoffs:           {length_cutoffs}")
    print(f"Final Generator MaxTokens:{current_max_tokens}")

    # 2. Per question: parsed yes/no and which variants exist
    print("\n" + "=" * 75)
    print("2. PER-QUESTION PARSING AND VARIANT STATUS")
    print("=" * 75)
    print(f"{'QID':<8} {'Parsed':<8} {'Retried':<9} {'Valid Count':<12} {'Valid Variants'}")
    print("-" * 75)
    for qr in question_reports:
        parsed_str = "Yes" if qr["parsed_ok"] else "No"
        retried_str = "Yes" if qr["retried"] else "No"
        variants_str = ", ".join(qr["valid_variants"]) if qr["valid_variants"] else "None"
        print(f"{qr['question_id']:<8} {parsed_str:<8} {retried_str:<9} {qr['valid_count']:<12} {variants_str}")

    # 3. Validation table per type: generated, valid, invalid, null
    print("\n" + "=" * 75)
    print("3. CANDIDATE VALIDATION TABLE PER TYPE")
    print("=" * 75)
    print(f"{'Candidate Type':<25} {'Generated':<10} {'Valid':<10} {'Invalid':<10} {'Null':<10}")
    print("-" * 75)
    for c_type, cnts in type_counts.items():
        print(f"{c_type:<25} {cnts['generated']:<10} {cnts['valid']:<10} {cnts['invalid']:<10} {cnts['null']:<10}")

    # 4. For EVERY invalid item: item_id, candidate text, validation.reasons
    print("\n" + "=" * 75)
    print("4. INVALID ITEMS DETAILS (FOR EVERY INVALID ITEM)")
    print("=" * 75)
    if not invalid_items:
        print("None! All generated variants passed automatic validation.")
    else:
        for idx, inv in enumerate(invalid_items, start=1):
            print(f"\n[{idx}/{len(invalid_items)}] Item ID: {inv.item_id}")
            print(f"Question ID:       {inv.question_id}")
            print(f"Candidate Text:    {inv.candidate_answer}")
            print(f"Validation Reasons:{inv.validation.reasons}")

    # 5. Count of valid items per question (how many have all 6 types, how many fewer)
    print("\n" + "=" * 75)
    print("5. VALID ITEMS PER QUESTION DISTRIBUTION")
    print("=" * 75)
    count_dist: Dict[int, int] = {}
    for qr in question_reports:
        vc = qr["valid_count"]
        count_dist[vc] = count_dist.get(vc, 0) + 1

    for count_val in range(6, -1, -1):
        num_qs = count_dist.get(count_val, 0)
        pct = (num_qs / len(question_reports) * 100) if question_reports else 0.0
        print(f"Questions with {count_val} valid types: {num_qs:2d} ({pct:5.1f}%)")

    # Questions with fewer than 6 valid types breakdown
    fewer_than_6 = [qr for qr in question_reports if qr["valid_count"] < 6]
    if fewer_than_6:
        print("\nBreakdown of questions with fewer than 6 valid types:")
        for qr in fewer_than_6:
            missing_types = [t for t in ALL_CANDIDATE_TYPES if t not in qr["valid_variants"]]
            print(f"- {qr['question_id']} ({qr['valid_count']}/6 valid): Missing/Invalid: {', '.join(missing_types)}")
    else:
        print("\nAll 36 questions have all 6 valid types!")

    # 6. Review sampling coverage table and path to candidate_review_sheet.csv
    print("\n" + "=" * 75)
    print("6. CANDIDATE REVIEW SHEET EXPORT (Section 7.5)")
    print("=" * 75)
    review_csv_path = Path("data/candidates/candidate_review_sheet.csv")
    export_candidates_review(
        input_path=out_p,
        output_path=review_csv_path,
        seed=settings.seed,
        data_dir="data",
    )
    print(f"Candidate review sheet successfully written to: {review_csv_path}")


def revalidate_offline(raw_gen_path: Path | str = "data/candidates/raw_generations.jsonl") -> None:
    """Run validation strictly offline on raw_generations.jsonl without making any API calls."""
    q_map = load_all_known_questions("data")
    dropped_ids = load_dropped_question_ids("data")
    path = Path(raw_gen_path)
    if not path.is_file():
        print(f"ERROR: {path} not found for offline revalidation.", file=sys.stderr)
        sys.exit(1)

    type_counts = {t: {"generated": 0, "valid": 0, "invalid": 0, "null": 0} for t in ALL_CANDIDATE_TYPES}
    invalid_attempt_1_items: List[CandidateItem] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            qid = entry.get("question_id")
            if not qid or qid not in q_map or qid in dropped_ids or qid == "q006":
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
                for c_type in type_counts:
                    type_counts[c_type]["null"] += 1
                continue

            items_dict, _ = parse_variants_from_dict(pj, q, entry.get("model", "qwen/qwen3.8-27b"))
            for c_type, item in items_dict.items():
                if item is None:
                    type_counts[c_type]["null"] += 1
                else:
                    type_counts[c_type]["generated"] += 1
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

    # Read records grouped by question_id
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            qid = entry.get("question_id")
            if qid:
                by_q.setdefault(qid, []).append(entry)

    all_items: List[CandidateItem] = []
    for qid, entries in by_q.items():
        if qid not in q_map:
            continue
        q = q_map[qid]
        # Attempt 1
        att1_entry = next((e for e in entries if e.get("attempt") == 1), entries[0])
        pj1 = att1_entry.get("parsed_json")
        if not pj1:
            clean_text, _, _ = strip_thinking_tags(att1_entry.get("raw_text", ""))
            json_str = extract_balanced_json(clean_text)
            if json_str:
                try:
                    pj1 = json.loads(json_str)
                except Exception:
                    pj1 = None

        if not pj1 or not isinstance(pj1, dict):
            continue

        model1 = att1_entry.get("generator_model") or att1_entry.get("model", "qwen/qwen3.8-27b")
        items_dict, _ = parse_variants_from_dict(
            pj1, q, generator_model=model1, attempt_used=1
        )

        # Attempt 2 (if present)
        att2_entry = next((e for e in entries if e.get("attempt") == 2), None)
        if att2_entry:
            pj2 = att2_entry.get("parsed_json")
            if not pj2:
                clean_text, _, _ = strip_thinking_tags(att2_entry.get("raw_text", ""))
                json_str = extract_balanced_json(clean_text)
                if json_str:
                    try:
                        pj2 = json.loads(json_str)
                    except Exception:
                        pj2 = None
            if pj2 and isinstance(pj2, dict):
                model2 = att2_entry.get("generator_model") or att2_entry.get("model", "qwen/qwen3.8-27b")
                retry_dict, _ = parse_variants_from_dict(
                    pj2, q, generator_model=model2, attempt_used=2, existing_items=items_dict
                )
                for c_type in ALL_CANDIDATE_TYPES:
                    old_it = items_dict.get(c_type)
                    # If old item was invalid, try retry replacement
                    if old_it is not None and not old_it.validation.auto_ok:
                        new_it = retry_dict.get(c_type)
                        if new_it is not None and new_it.validation.auto_ok:
                            items_dict[c_type] = new_it

        for c_type in ALL_CANDIDATE_TYPES:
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
    parser.add_argument("--n-questions", type=int, default=36, help="Number of questions to process")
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

    settings = load_config(args.config)
    target_model = args.model or settings.generator.model
    if not target_model:
        raise ValueError("No generator model specified in config or via --model")

    n_q = args.dry_run if args.dry_run is not None else args.n_questions
    asyncio.run(
        generate_candidates_async(
            settings=settings,
            target_model=target_model,
            n_questions=n_q,
        )
    )


if __name__ == "__main__":
    main()
