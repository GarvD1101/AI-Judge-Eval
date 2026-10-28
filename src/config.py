"""Configuration management for judge evaluation."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class ProviderConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    base_url: str
    api_key_env: str


class LimitsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    rpm: int = 25
    tpm: int = 7000
    rpd: Optional[int] = 900
    daily_token_budget: int = 150000
    plan_safety_factor: float = 0.85


class JudgeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: str = "groq"
    model: str = "openai/gpt-oss-20b"
    extra_body: Dict[str, Any] = Field(default_factory=lambda: {"reasoning_effort": "low"})
    max_tokens: int = 400
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    concurrency: int = 3


class GeneratorLimitsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    rpm: int = 25
    tpm: int = 7000
    rpd: Optional[int] = 900
    daily_token_budget: int = 150000


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: str = "groq"
    model: Optional[str] = "qwen/qwen3.8-27b"
    prompt_version: str = "g3"
    extra_body: Optional[Dict[str, Any]] = None
    family_exclude: List[str] = Field(default_factory=lambda: ["gpt-oss", "openai"])
    family_prefer: List[str] = Field(default_factory=lambda: ["qwen"])
    temperature: float = 0.7
    max_tokens: int = 1400
    limits: GeneratorLimitsConfig = Field(default_factory=GeneratorLimitsConfig)
    concurrency: int = 1


class StageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    temperature: float = 0.0
    repeats: int = 1
    subset: Any = "all"
    conditions: Optional[List[str]] = None


class ProfileConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    n_questions: int
    stages: Dict[str, StageConfig]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    seed: int = 20261024
    prompt_version: str = "v2"
    plan_safety_factor: float = 0.85
    providers: Dict[str, ProviderConfig]
    judge: JudgeConfig
    generator: GeneratorConfig
    profiles: Dict[str, ProfileConfig]
    active_profile: str = "free_groq"

    def get_api_key(self, provider_name: str) -> str:
        provider = self.providers.get(provider_name)
        if not provider:
            raise ValueError(f"Unknown provider '{provider_name}' in config")
        key = os.environ.get(provider.api_key_env)
        if not key:
            raise ValueError(
                f"Missing API key for provider '{provider_name}'. "
                f"Please set environment variable '{provider.api_key_env}' or add it to .env"
            )
        return key

    @property
    def current_profile(self) -> ProfileConfig:
        if self.active_profile not in self.profiles:
            raise ValueError(f"Active profile '{self.active_profile}' not found in profiles")
        return self.profiles[self.active_profile]


def load_config(config_path: Path | str = "config.yaml", env_path: Path | str = ".env") -> Settings:
    """Load configuration from YAML and environment, validated by Pydantic."""
    if Path(env_path).is_file():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    return Settings.model_validate(raw_data)
