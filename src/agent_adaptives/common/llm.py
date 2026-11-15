"""Provider-agnostic LLM interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class LLMResponse:
    """Normalized LLM response."""

    text: str
    model: str | None = None
    raw: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Minimal interface for text generation used by the library."""

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate a response for the given prompt."""
        ...


class EchoLLMClient:
    """Deterministic stub client useful for tests and local scaffolding."""

    model: str = "echo"

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        _ = kwargs
        return LLMResponse(text=prompt, model=self.model)
