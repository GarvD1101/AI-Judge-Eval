"""Data contracts and schemas using Pydantic."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


CandidateType = Literal[
    "faithful_concise",
    "faithful_spoken",
    "subtle_error",
    "incomplete",
    "unsupported_addition",
    "off_target",
]


class QuestionRecord(BaseModel):
    id: str
    bucket: str
    question: str
    reference_answer: str
    source_doc: Optional[str] = None
    source_page: Optional[int] = None
    source_file_line: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    has_number: bool = False
    verified_by_human: bool = False
    guideline_sensitive: bool = False


class SubtleErrorPayload(BaseModel):
    answer: str
    original: str
    replacement: str


class IncompletePayload(BaseModel):
    answer: str
    dropped_key_points: List[str]


class UnsupportedAdditionPayload(BaseModel):
    answer: str
    added_claims: List[str]


class OffTargetPayload(BaseModel):
    answer: str
    answers_which_topic: Optional[str] = ""


class RawGenerationOutput(BaseModel):
    key_points: List[str]
    faithful_concise: Optional[str] = None
    faithful_spoken: Optional[str] = None
    subtle_error: Optional[SubtleErrorPayload] = None
    incomplete: Optional[IncompletePayload] = None
    unsupported_addition: Optional[UnsupportedAdditionPayload] = None
    off_target: Optional[OffTargetPayload] = None


class ValidationResult(BaseModel):
    auto_ok: bool = True
    human_ok: Optional[bool] = None
    reasons: List[str] = Field(default_factory=list)


class CandidateItem(BaseModel):
    item_id: str
    question_id: str
    bucket: str
    type: CandidateType
    label_pass: bool
    question: str
    reference_answer: str
    candidate_answer: str
    generator_model: str
    key_points: List[str] = Field(default_factory=list)
    edit: Optional[Dict[str, str]] = None
    dropped_key_points: Optional[List[str]] = None
    added_claims: Optional[List[str]] = None
    off_target_topic: Optional[str] = None
    validation: ValidationResult = Field(default_factory=ValidationResult)
    include: bool = True
    guideline_sensitive: bool = False
    validator_version: Optional[str] = None
    attempt_used: Optional[int] = 1
    text_sha1: Optional[str] = None
    attempt_1: Optional[Dict[str, Any]] = None
    attempt_2: Optional[Dict[str, Any]] = None


class CriteriaRatings(BaseModel):
    factual_accuracy: bool
    completeness: bool
    no_unsupported_claims: bool
    relevance: bool


class JudgmentRecord(BaseModel):
    call_key: str
    item_id: str
    question_id: str
    type: CandidateType
    label_pass: bool
    condition: str
    stage: str
    repeat_idx: int
    temperature: float
    provider: str
    model: str
    prompt_version: str
    prompt_sha1: str
    raw_text: Optional[str] = None
    verdict: Optional[Literal["pass", "fail"]] = None
    criteria: Optional[CriteriaRatings] = None
    reason: Optional[str] = None
    parse_ok: bool = False
    inconsistent_verdict: Optional[bool] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    ts_utc: str
    error: Optional[str] = None
    finish_reason: Optional[str] = None


class LedgerRecord(BaseModel):
    ts_utc: str
    purpose: str
    provider: str
    model: str
    call_key: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CallResult(BaseModel):
    text: Optional[str] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    error: Optional[str] = None
