"""Tests for candidate review export/import, prompts, planner, and judge runner utilities."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import pytest

from src.export_review import (
    REVIEW_COLUMNS,
    export_candidates_review,
    sample_candidates_for_review,
)
from src.import_review import import_candidates_review
from src.plan_budget import generate_budget_plan
from src.prompts import build_messages, prompt_sha1
from src.run_judge import build_work_list, make_call_key, select_stage_items
from src.schemas import CandidateItem, ValidationResult


def _make_dummy_item(
    item_id: str,
    c_type: str,
    qid: str = "q001",
    label_pass: bool = True,
    cand_text: str = "A valid candidate text for testing.",
) -> CandidateItem:
    return CandidateItem(
        item_id=item_id,
        question_id=qid,
        type=c_type,
        bucket="A_antenatal",
        label_pass=label_pass,
        generator_model="qwen/qwen3.8-27b",
        candidate_answer=cand_text,
        question="What is the recommended care?",
        reference_answer="Follow recommended ANC care.",
        validation=ValidationResult(auto_ok=True, reasons=[]),
    )


def test_export_review_sampling_rule():
    # Create 10 items of each type (60 items total)
    items = []
    types = [
        "subtle_error",
        "faithful_concise",
        "faithful_spoken",
        "incomplete",
        "unsupported_addition",
        "off_target",
    ]
    for t in types:
        is_pass = t in ("faithful_concise", "faithful_spoken")
        for i in range(10):
            items.append(_make_dummy_item(f"{t}_{i}", t, label_pass=is_pass))

    sampled, stats = sample_candidates_for_review(items, seed=42)

    # 100% for subtle_error, faithful_concise, faithful_spoken
    assert stats["subtle_error"]["sampled"] == 10
    assert stats["faithful_concise"]["sampled"] == 10
    assert stats["faithful_spoken"]["sampled"] == 10

    # 40% of 10 = 4 for incomplete, unsupported_addition, off_target
    assert stats["incomplete"]["sampled"] == 4
    assert stats["unsupported_addition"]["sampled"] == 4
    assert stats["off_target"]["sampled"] == 4

    assert len(sampled) == 10 + 10 + 10 + 4 + 4 + 4  # 42 total


def test_export_and_import_review_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        items_all_path = tmp_path / "items_all.jsonl"
        csv_path = tmp_path / "candidate_review_sheet.csv"
        items_final_path = tmp_path / "items_final.jsonl"

        # Create dummy items
        items = [
            _make_dummy_item("it1", "faithful_concise", label_pass=True),
            _make_dummy_item("it2", "subtle_error", label_pass=False),
            _make_dummy_item("it3", "incomplete", label_pass=False),
        ]
        with open(items_all_path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(it.model_dump_json() + "\n")

        # 1. Export review
        export_candidates_review(
            input_path=items_all_path,
            output_path=csv_path,
            seed=42,
            data_dir="data",
        )
        assert csv_path.is_file()

        # Check CSV header
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            assert list(reader.fieldnames) == REVIEW_COLUMNS
            rows = list(reader)
            assert len(rows) == 3

        # Simulate human review:
        # it1: human agrees PASS, ok=Y
        # it2: human disagrees (marks PASS), should be excluded!
        # it3: human marks ok=N, should be excluded!
        rows[0]["human_label (PASS/FAIL)"] = "PASS"
        rows[0]["human_ok (Y/N)"] = "Y"

        rows[1]["human_label (PASS/FAIL)"] = "PASS"  # intended was FAIL
        rows[1]["human_ok (Y/N)"] = "Y"

        rows[2]["human_label (PASS/FAIL)"] = "FAIL"
        rows[2]["human_ok (Y/N)"] = "N"  # human_ok = N

        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        # 2. Import review
        type_agree, final_items = import_candidates_review(
            csv_path=csv_path,
            items_in=items_all_path,
            items_out=items_final_path,
        )

        # Only it1 should be included
        assert len(final_items) == 1
        assert final_items[0].item_id == "it1"
        assert final_items[0].include is True


def test_prompts_sha1_and_build_messages():
    conditions = ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
    for c in conditions:
        sha1 = prompt_sha1(c)
        assert len(sha1) == 40
        assert all(ch in "0123456789abcdef" for ch in sha1)

        msgs = build_messages(c, "What is ANC?", "ANC is antenatal care.", "ANC means 4 visits.")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert "<question>What is ANC?</question>" in msgs[1]["content"]
        assert "<candidate_answer>ANC means 4 visits.</candidate_answer>" in msgs[1]["content"]
        if "reference" in c:
            assert "<reference_answer>ANC is antenatal care.</reference_answer>" in msgs[1]["content"]


def test_budget_planner_generation():
    plan = generate_budget_plan(config_path="config.yaml", target_days=4)
    assert "BUDGET AND EXECUTION PLAN" in plan
    assert "Daily Token Budget:" in plan
    assert "STAGE BREAKDOWN:" in plan
    assert "DAILY EXECUTION SCHEDULE:" in plan
    assert "python -m src.run_judge --stage s1_primary" in plan


def test_run_judge_work_list_and_key():
    items = [
        _make_dummy_item("it1", "faithful_concise"),
        _make_dummy_item("it2", "subtle_error"),
    ]
    work = build_work_list(items, stage="s1_primary", repeats=1, seed=42)
    # 2 items x 4 conditions x 1 repeat = 8 calls
    assert len(work) == 8
    key = make_call_key("it1", "C0_bare", "s1_primary", 0)
    assert key == "it1__C0_bare__s1_primary__r0"
