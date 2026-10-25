"""Tests for ledger tracking, rolling 24-hour token sums, and budget guard."""
import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import pytest

from src.llm_client import (
    DailyBudgetReached,
    LLMClient,
    get_rolling_24h_tokens,
)
from src.schemas import LedgerRecord


def test_rolling_window_sum(tmp_path: Path):
    ledger_file = tmp_path / "ledger.jsonl"
    now = datetime(2026, 10, 24, 12, 0, 0, tzinfo=timezone.utc)

    # Record 1: 25 hours ago (outside window)
    r1 = LedgerRecord(
        ts_utc=(now - timedelta(hours=25)).isoformat(),
        purpose="judge",
        provider="groq",
        model="openai/gpt-oss-20b",
        call_key="k1",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )
    # Record 2: 10 hours ago (inside window)
    r2 = LedgerRecord(
        ts_utc=(now - timedelta(hours=10)).isoformat(),
        purpose="judge",
        provider="groq",
        model="openai/gpt-oss-20b",
        call_key="k2",
        prompt_tokens=200,
        completion_tokens=100,
        total_tokens=300,
    )
    # Record 3: 1 hour ago (inside window)
    r3 = LedgerRecord(
        ts_utc=(now - timedelta(hours=1)).isoformat(),
        purpose="judge",
        provider="groq",
        model="openai/gpt-oss-20b",
        call_key="k3",
        prompt_tokens=300,
        completion_tokens=100,
        total_tokens=400,
    )
    # Record 4: different model (should be ignored)
    r4 = LedgerRecord(
        ts_utc=(now - timedelta(hours=2)).isoformat(),
        purpose="judge",
        provider="groq",
        model="other/model",
        call_key="k4",
        prompt_tokens=500,
        completion_tokens=500,
        total_tokens=1000,
    )

    with open(ledger_file, "w", encoding="utf-8") as f:
        for r in [r1, r2, r3, r4]:
            f.write(r.model_dump_json() + "\n")

    total, earliest_free = get_rolling_24h_tokens(
        ledger_file, "groq", "openai/gpt-oss-20b", now_utc=now
    )
    # r2 (300) + r3 (400) = 700
    assert total == 700
    assert earliest_free is not None
    # r2 was 10 hours ago, so it frees at now - 10h + 24h = now + 14h
    expected_free = now - timedelta(hours=10) + timedelta(hours=24)
    assert earliest_free == expected_free


def test_budget_guard_trips(tmp_path: Path):
    async def run():
        ledger_file = tmp_path / "ledger.jsonl"
        now = datetime.now(timezone.utc)

        # Write 199,500 tokens in ledger
        rec = LedgerRecord(
            ts_utc=now.isoformat(),
            purpose="judge",
            provider="groq",
            model="openai/gpt-oss-20b",
            call_key="k1",
            prompt_tokens=150000,
            completion_tokens=49500,
            total_tokens=199500,
        )
        with open(ledger_file, "w", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")

        client = LLMClient(
            provider="groq",
            base_url="https://example.com",
            api_key="mock-key",
            daily_token_budget=200000,
            ledger_path=ledger_file,
        )

        # Estimated tokens: ceil(100/3.5) + 1000 = 29 + 1000 = 1029
        # 199500 + 1029 = 200529 > 200000 -> Should trip DailyBudgetReached
        messages = [{"role": "user", "content": "a" * 100}]

        with pytest.raises(DailyBudgetReached) as exc_info:
            await client.chat(
                messages,
                model="openai/gpt-oss-20b",
                max_tokens=1000,
                call_key="k2",
            )
        assert "Rolling 24h token budget reached" in str(exc_info.value)

    asyncio.run(run())


def test_concurrent_appends_produce_valid_jsonl(tmp_path: Path):
    async def run():
        ledger_file = tmp_path / "ledger.jsonl"
        client = LLMClient(
            provider="groq",
            base_url="https://example.com",
            api_key="mock-key",
            ledger_path=ledger_file,
        )

        num_concurrent = 50

        async def worker(i: int):
            rec = LedgerRecord(
                ts_utc=datetime.now(timezone.utc).isoformat(),
                purpose="test",
                provider="groq",
                model="model-a",
                call_key=f"key_{i}",
                prompt_tokens=i,
                completion_tokens=i * 2,
                total_tokens=i * 3,
            )
            await client.append_ledger(rec)

        await asyncio.gather(*(worker(i) for i in range(num_concurrent)))

        # Verify all lines exist and are valid JSON
        with open(ledger_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == num_concurrent
        for line in lines:
            data = json.loads(line)
            assert "call_key" in data
            assert data["provider"] == "groq"

    asyncio.run(run())
