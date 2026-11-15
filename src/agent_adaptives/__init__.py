"""agent-adaptives: behavior, knowledge, and model adaptation primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "Settings",
    "LLMClient",
    "LLMResponse",
    "Trace",
    "TraceEvent",
    "SkillDraft",
    "Skill",
    "GraphNode",
    "GraphEdge",
    "RetrievalResult",
]

__version__ = "0.1.12"

if TYPE_CHECKING:
    from .common.config import Settings
    from .common.llm import LLMClient, LLMResponse
    from .common.schemas import (
        GraphEdge,
        GraphNode,
        RetrievalResult,
        Skill,
        SkillDraft,
        Trace,
        TraceEvent,
    )


def __getattr__(name: str) -> Any:
    if name in {"Settings"}:
        from .common.config import Settings

        return Settings
    if name in {"LLMClient", "LLMResponse"}:
        from .common import llm

        return getattr(llm, name)
    if name in {
        "GraphEdge",
        "GraphNode",
        "RetrievalResult",
        "Skill",
        "SkillDraft",
        "Trace",
        "TraceEvent",
    }:
        from .common import schemas

        return getattr(schemas, name)
    raise AttributeError(name)
