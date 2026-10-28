"""Asynchronous LLM client with sliding window limiter, rolling daily guard, and retries."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openai
from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.schemas import CallResult, LedgerRecord

logger = logging.getLogger("llm_client")


class DailyBudgetReached(Exception):
    """Raised when the rolling 24-hour token budget is exceeded."""

    def __init__(self, message: str, next_free_at: Optional[str] = None):
        super().__init__(message)
        self.next_free_at = next_free_at


def get_rolling_24h_tokens(
    ledger_path: Path | str,
    provider: str,
    model: str,
    now_utc: Optional[datetime] = None,
) -> Tuple[int, Optional[datetime]]:
    """Sum total_tokens for provider+model over the rolling last 24 hours.

    Returns (total_tokens_24h, earliest_timestamp_that_frees_budget).
    """
    path = Path(ledger_path)
    if not path.is_file():
        return 0, None

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    window_start = now_utc - timedelta(hours=24)
    total_tokens = 0
    records_in_window: List[Tuple[datetime, int]] = []

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if data.get("provider") != provider or data.get("model") != model:
                    continue

                ts_str = data.get("ts_utc")
                if not ts_str:
                    continue
                try:
                    rec_ts = datetime.fromisoformat(ts_str)
                    if rec_ts.tzinfo is None:
                        rec_ts = rec_ts.replace(tzinfo=timezone.utc)
                except ValueError:
                    continue

                if rec_ts >= window_start:
                    tok = int(data.get("total_tokens", 0))
                    total_tokens += tok
                    records_in_window.append((rec_ts, tok))
    except Exception as e:
        logger.warning("Error reading ledger %s: %s", path, e)

    earliest_free_at: Optional[datetime] = None
    if records_in_window:
        records_in_window.sort(key=lambda x: x[0])
        # The earliest record will drop out after 24h
        earliest_free_at = records_in_window[0][0] + timedelta(hours=24)

    return total_tokens, earliest_free_at


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter enforcing 0.85 * TPM and 0.85 * RPM over 60 seconds."""

    def __init__(self, rpm: int, tpm: int):
        self.rpm = rpm
        self.tpm = tpm
        self.rpm_limit = 0.85 * rpm
        self.tpm_limit = 0.85 * tpm
        self.calls: List[Dict[str, Any]] = []  # list of {"id": int, "time": float, "tokens": int}
        self._next_id: int = 0
        self.lock = asyncio.Lock()

    def _purge(self, now: float) -> None:
        cutoff = now - 60.0
        self.calls = [c for c in self.calls if c["time"] > cutoff]

    async def acquire(self, estimated_tokens: int) -> int:
        while True:
            async with self.lock:
                now = time.monotonic()
                self._purge(now)

                current_requests = len(self.calls)
                current_tokens = sum(c["tokens"] for c in self.calls)

                # Check if we can proceed
                can_proceed = True
                wait_time = 0.0

                if current_requests + 1 > self.rpm_limit:
                    can_proceed = False
                    # Wait until the oldest call expires
                    if self.calls:
                        wait_time = max(wait_time, 60.0 - (now - self.calls[0]["time"]) + 0.05)

                if current_tokens + estimated_tokens > self.tpm_limit:
                    can_proceed = False
                    # Find how long to wait until enough tokens expire
                    tokens_needed = (current_tokens + estimated_tokens) - self.tpm_limit
                    accumulated = 0
                    for c in self.calls:
                        accumulated += c["tokens"]
                        if accumulated >= tokens_needed:
                            wait_time = max(wait_time, 60.0 - (now - c["time"]) + 0.05)
                            break

                if can_proceed:
                    self._next_id += 1
                    call_id = self._next_id
                    # Reserve estimated tokens
                    self.calls.append({"id": call_id, "time": now, "tokens": estimated_tokens})
                    return call_id

            # Wait outside the lock
            if wait_time > 0:
                await asyncio.sleep(wait_time)
            else:
                await asyncio.sleep(0.1)

    async def record_actual(self, call_id: int, actual_tokens: int) -> None:
        """Update reservation with real usage, freeing unused headroom."""
        async with self.lock:
            for c in self.calls:
                if c["id"] == call_id:
                    c["tokens"] = actual_tokens
                    break


class LLMClient:
    """Async LLM client managing OpenAI-compatible providers."""

    def __init__(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        limits_rpm: int = 25,
        limits_tpm: int = 7000,
        daily_token_budget: int = 200000,
        concurrency: int = 3,
        ledger_path: Path | str = "results/ledger.jsonl",
    ):
        self.provider = provider
        self.base_url = base_url
        self.daily_token_budget = daily_token_budget
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.semaphore = asyncio.Semaphore(concurrency)
        self.limiter = SlidingWindowRateLimiter(rpm=limits_rpm, tpm=limits_tpm)
        self.ledger_path = Path(ledger_path)
        self.ledger_lock = asyncio.Lock()
        self.rate_limit_429_count = 0

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        role: str = "judge",
        ledger_path: Path | str = "results/ledger.jsonl",
    ) -> LLMClient:
        """Construct an LLMClient instance from Settings object."""
        if role == "judge":
            provider = settings.judge.provider
            limits = settings.judge.limits
            concurrency = settings.judge.concurrency
        elif role == "generator":
            provider = settings.generator.provider
            limits = settings.generator.limits
            concurrency = settings.generator.concurrency
        else:
            raise ValueError(f"Unknown role '{role}'")

        prov_cfg = settings.providers[provider]
        api_key = settings.get_api_key(provider)
        return cls(
            provider=provider,
            base_url=prov_cfg.base_url,
            api_key=api_key,
            limits_rpm=limits.rpm,
            limits_tpm=limits.tpm,
            daily_token_budget=limits.daily_token_budget,
            concurrency=concurrency,
            ledger_path=ledger_path,
        )

    async def append_ledger(self, record: LedgerRecord) -> None:
        """Safely append a ledger entry using an asyncio lock."""
        async with self.ledger_lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
                f.flush()

    def estimate_prompt_tokens(self, messages: List[Dict[str, Any]], max_tokens: int) -> int:
        """Estimate tokens as ceil(len(prompt_chars)/3.5) + max_tokens."""
        total_chars = 0
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
        prompt_est = math.ceil(total_chars / 3.5)
        return prompt_est + max_tokens

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 200,
        extra_body: Optional[Dict[str, Any]] = None,
        purpose: str = "judge",
        call_key: str = "",
    ) -> CallResult:
        """Send chat completion request with rate limiting, retries, and ledger recording."""
        est_tokens = self.estimate_prompt_tokens(messages, max_tokens)

        # 1. Daily budget check
        current_24h, next_free = get_rolling_24h_tokens(
            self.ledger_path, self.provider, model
        )
        if current_24h + est_tokens > self.daily_token_budget:
            free_str = next_free.isoformat() if next_free else "unknown"
            msg = (
                f"Rolling 24h token budget reached for {self.provider}/{model}: "
                f"used {current_24h} + est {est_tokens} > limit {self.daily_token_budget}. "
                f"Next budget frees around {free_str}."
            )
            logger.warning(msg)
            raise DailyBudgetReached(msg, next_free_at=free_str)

        # 2. Acquire sliding-window rate limit and concurrency semaphore
        reservation_id = await self.limiter.acquire(est_tokens)

        async with self.semaphore:
            start_time = time.perf_counter()
            call_res: Optional[CallResult] = None
            max_attempts = 6
            last_exception: Optional[Exception] = None
            current_extra_body = extra_body

            for attempt in range(1, max_attempts + 1):
                try:
                    kwargs: Dict[str, Any] = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if current_extra_body:
                        kwargs["extra_body"] = current_extra_body

                    try:
                        response = await self.client.chat.completions.create(**kwargs)
                    except openai.BadRequestError as bad_req_err:
                        err_str = str(bad_req_err).lower()
                        if current_extra_body and ("reasoning_effort" in err_str or "extra_body" in err_str or "unrecognized" in err_str):
                            logger.warning(
                                "Model %s rejected reasoning_effort/extra_body (%s). Dropping parameter and retrying immediately...",
                                model,
                                bad_req_err,
                            )
                            current_extra_body = None
                            kwargs.pop("extra_body", None)
                            response = await self.client.chat.completions.create(**kwargs)
                        else:
                            raise

                    latency = round(time.perf_counter() - start_time, 3)

                    choice = response.choices[0]
                    content = choice.message.content
                    finish_reason = choice.finish_reason

                    p_tokens = (
                        response.usage.prompt_tokens if response.usage else 0
                    )
                    c_tokens = (
                        response.usage.completion_tokens if response.usage else 0
                    )
                    t_tokens = (
                        response.usage.total_tokens
                        if response.usage
                        else p_tokens + c_tokens
                    )

                    # Update rate limiter with actual tokens used
                    await self.limiter.record_actual(reservation_id, t_tokens)

                    # Check for empty response
                    cleaned_text = content.strip() if content else None
                    if not cleaned_text:
                        cleaned_text = None

                    call_res = CallResult(
                        text=cleaned_text,
                        finish_reason=finish_reason,
                        prompt_tokens=p_tokens,
                        completion_tokens=c_tokens,
                        total_tokens=t_tokens,
                        latency_s=latency,
                        error=None if cleaned_text else "Empty response",
                    )

                    # Log success (Never log request headers or keys)
                    logger.info(
                        "LLM chat ok: provider=%s model=%s purpose=%s p_tokens=%d c_tokens=%d total=%d latency=%.2fs finish_reason=%s",
                        self.provider,
                        model,
                        purpose,
                        p_tokens,
                        c_tokens,
                        t_tokens,
                        latency,
                        finish_reason,
                    )

                    # Record to ledger
                    ledger_entry = LedgerRecord(
                        ts_utc=datetime.now(timezone.utc).isoformat(),
                        purpose=purpose,
                        provider=self.provider,
                        model=model,
                        call_key=call_key,
                        prompt_tokens=p_tokens,
                        completion_tokens=c_tokens,
                        total_tokens=t_tokens,
                    )
                    await self.append_ledger(ledger_entry)
                    return call_res

                except openai.RateLimitError as e:
                    self.rate_limit_429_count += 1
                    last_exception = e
                    err_msg = str(e).lower()
                    # Check for daily/TPD rate limit
                    if "per day" in err_msg or "tpd" in err_msg or "requests per day" in err_msg:
                        logger.error("Provider daily limit reached via 429: %s", e)
                        raise DailyBudgetReached(f"Provider daily rate limit hit: {e}")

                    if attempt == max_attempts:
                        break

                    # Honor retry-after if provided
                    retry_after: Optional[float] = None
                    if hasattr(e, "response") and e.response is not None:
                        ra_header = e.response.headers.get("retry-after")
                        if ra_header:
                            try:
                                retry_after = float(ra_header)
                            except ValueError:
                                pass

                    if retry_after is not None:
                        sleep_s = retry_after + random.uniform(0.1, 0.5)
                    else:
                        sleep_s = (2 ** (attempt - 1)) + random.uniform(0.1, 1.0)

                    logger.warning(
                        "Rate limit 429 on attempt %d/%d for %s/%s. Sleeping %.2fs...",
                        attempt,
                        max_attempts,
                        self.provider,
                        model,
                        sleep_s,
                    )
                    await asyncio.sleep(sleep_s)

                except (openai.InternalServerError, openai.APIConnectionError, openai.APITimeoutError) as e:
                    last_exception = e
                    if attempt == max_attempts:
                        break
                    sleep_s = (2 ** (attempt - 1)) + random.uniform(0.1, 1.0)
                    logger.warning(
                        "Transient error %s on attempt %d/%d for %s/%s. Sleeping %.2fs...",
                        type(e).__name__,
                        attempt,
                        max_attempts,
                        self.provider,
                        model,
                        sleep_s,
                    )
                    await asyncio.sleep(sleep_s)

                except Exception as e:
                    last_exception = e
                    logger.error("Non-retryable error in LLM chat: %s", e)
                    break

            latency = round(time.perf_counter() - start_time, 3)
            await self.limiter.record_actual(reservation_id, 0)
            return CallResult(
                text=None,
                finish_reason="error",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_s=latency,
                error=str(last_exception),
            )
