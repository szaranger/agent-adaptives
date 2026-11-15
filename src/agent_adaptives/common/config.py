"""Runtime configuration for agent-adaptives."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from pydantic import Field
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _HAS_PYDANTIC_SETTINGS = True
except Exception:  # pragma: no cover - fallback path
    Field = None  # type: ignore[assignment]
    BaseSettings = object  # type: ignore[assignment]
    SettingsConfigDict = dict  # type: ignore[assignment]
    _HAS_PYDANTIC_SETTINGS = False


if _HAS_PYDANTIC_SETTINGS:

    class Settings(BaseSettings):
        """Library settings loaded from environment variables or `.env`."""

        model_config = SettingsConfigDict(
            env_prefix="AGENT_ADAPTIVES_",
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

        llm_provider: str = "openai"
        llm_model: str = "gpt-4o-mini"
        base_model: str | None = None
        adapter_model: str | None = None
        data_dir: Path = Field(default_factory=lambda: Path("data"))
        skills_dir: Path = Field(default_factory=lambda: Path("skills"))

        def ensure_directories(self) -> None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.skills_dir.mkdir(parents=True, exist_ok=True)

else:

    @dataclass(slots=True)
    class Settings:
        """Minimal env-based settings fallback when pydantic-settings is unavailable."""

        llm_provider: str = "openai"
        llm_model: str = "gpt-4o-mini"
        base_model: str | None = None
        adapter_model: str | None = None
        data_dir: Path = Path("data")
        skills_dir: Path = Path("skills")

        def __init__(self, **overrides):
            def _get(name: str, default):
                return os.getenv(f"AGENT_ADAPTIVES_{name}", default)

            self.llm_provider = overrides.get("llm_provider", _get("LLM_PROVIDER", "openai"))
            self.llm_model = overrides.get("llm_model", _get("LLM_MODEL", "gpt-4o-mini"))
            self.base_model = overrides.get("base_model", _get("BASE_MODEL", None))
            self.adapter_model = overrides.get("adapter_model", _get("ADAPTER_MODEL", None))
            self.data_dir = Path(overrides.get("data_dir", _get("DATA_DIR", "data")))
            self.skills_dir = Path(overrides.get("skills_dir", _get("SKILLS_DIR", "skills")))

        def ensure_directories(self) -> None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.skills_dir.mkdir(parents=True, exist_ok=True)
