"""Core data schemas shared across adaptation layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

try:  # Optional dependency for richer validation/serialization.
    from pydantic import BaseModel, Field

    _HAS_PYDANTIC = True
except Exception:  # pragma: no cover - fallback path
    BaseModel = object  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    _HAS_PYDANTIC = False


def _to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()  # type: ignore[no-any-return]
    if hasattr(value, "dict"):
        return value.dict()  # type: ignore[no-any-return]
    if hasattr(value, "__dict__"):
        return asdict(value) if hasattr(value, "__dataclass_fields__") else dict(vars(value))
    raise TypeError(f"Cannot convert {type(value)!r} to dict")


if _HAS_PYDANTIC:

    class _SchemaBase(BaseModel):
        def to_dict(self) -> dict[str, Any]:
            return self.model_dump(mode="json", exclude_none=True)

        @classmethod
        def from_dict(cls, data: dict[str, Any]):
            return cls.model_validate(data)

    class TraceEvent(_SchemaBase):
        """A single event in an agent trace."""

        type: Literal["message", "tool_call", "tool_result", "error", "fix", "outcome"] = "message"
        content: str = ""
        metadata: dict[str, Any] = Field(default_factory=dict)
        timestamp: datetime | str | None = None

    class Trace(_SchemaBase):
        """Normalized record of an agent run."""

        id: str
        task: str | None = None
        success: bool | None = None
        events: list[TraceEvent] = Field(default_factory=list)
        metadata: dict[str, Any] = Field(default_factory=dict)

    class SkillDraft(_SchemaBase):
        """Candidate skill proposed from trace analysis."""

        name: str
        description: str
        trigger: str | None = None
        steps: list[str] = Field(default_factory=list)
        guardrails: list[str] = Field(default_factory=list)
        source_trace_ids: list[str] = Field(default_factory=list)
        rationale: str | None = None

    class Skill(_SchemaBase):
        """Approved/promoted skill artifact."""

        name: str
        version: str = "1.0.0"
        description: str
        trigger: str | None = None
        steps: list[str] = Field(default_factory=list)
        guardrails: list[str] = Field(default_factory=list)
        approved: bool = True
        approved_reason: str | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)

    class GraphNode(_SchemaBase):
        id: str
        kind: Literal["file", "function", "class", "module", "symbol"] = "symbol"
        name: str
        path: str | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)

    class GraphEdge(_SchemaBase):
        source: str
        target: str
        kind: Literal["imports", "calls", "co_edits", "defines", "contains", "related"] = "related"
        weight: float = 1.0
        metadata: dict[str, Any] = Field(default_factory=dict)

    class RetrievalResult(_SchemaBase):
        node_id: str
        score: float
        source: Literal["graph", "regex", "text", "hybrid"] = "graph"
        metadata: dict[str, Any] = Field(default_factory=dict)

else:

    import dataclasses as _dc

    def _dc_filter(cls, data: dict[str, Any]) -> dict[str, Any]:
        fields = {f.name for f in _dc.fields(cls)}
        return {k: v for k, v in data.items() if k in fields}

    @dataclass(slots=True)
    class TraceEvent:
        type: str = "message"
        content: str = ""
        metadata: dict[str, Any] = field(default_factory=dict)
        timestamp: datetime | str | None = None

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "TraceEvent":
            payload = _dc_filter(cls, dict(data))
            obj = cls(**payload)
            # preserve unknown fields in metadata
            extras = {k: v for k, v in data.items() if k not in payload}
            if extras:
                obj.metadata = {**extras, **(obj.metadata or {})}
            return obj

    @dataclass(slots=True)
    class Trace:
        id: str
        task: str | None = None
        success: bool | None = None
        events: list[TraceEvent] = field(default_factory=list)
        metadata: dict[str, Any] = field(default_factory=dict)

        def to_dict(self) -> dict[str, Any]:
            d = asdict(self)
            d["events"] = [e.to_dict() if hasattr(e, "to_dict") else _to_dict(e) for e in self.events]
            return d

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "Trace":
            events = [TraceEvent.from_dict(e) if isinstance(e, dict) else e for e in data.get("events", [])]
            payload = _dc_filter(cls, dict(data))
            payload["id"] = str(data.get("id", payload.get("id", "trace")))
            payload["events"] = events
            if "metadata" in payload and payload["metadata"] is None:
                payload["metadata"] = {}
            obj = cls(**payload)
            extras = {k: v for k, v in data.items() if k not in _dc_filter(cls, data) and k not in {"events", "messages", "steps"}}
            if extras:
                obj.metadata = {**extras, **(obj.metadata or {})}
            return obj

    @dataclass(slots=True)
    class SkillDraft:
        name: str
        description: str
        trigger: str | None = None
        steps: list[str] = field(default_factory=list)
        guardrails: list[str] = field(default_factory=list)
        source_trace_ids: list[str] = field(default_factory=list)
        rationale: str | None = None

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "SkillDraft":
            payload = _dc_filter(cls, dict(data))
            return cls(**payload)

    @dataclass(slots=True)
    class Skill:
        name: str
        version: str = "1.0.0"
        description: str = ""
        trigger: str | None = None
        steps: list[str] = field(default_factory=list)
        guardrails: list[str] = field(default_factory=list)
        approved: bool = True
        approved_reason: str | None = None
        metadata: dict[str, Any] = field(default_factory=dict)

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "Skill":
            payload = _dc_filter(cls, dict(data))
            obj = cls(**payload)
            extras = {k: v for k, v in data.items() if k not in _dc_filter(cls, data)}
            if extras:
                obj.metadata = {**(obj.metadata or {}), **extras}
            return obj

    @dataclass(slots=True)
    class GraphNode:
        id: str
        kind: str = "symbol"
        name: str = ""
        path: str | None = None
        metadata: dict[str, Any] = field(default_factory=dict)

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "GraphNode":
            payload = _dc_filter(cls, dict(data))
            obj = cls(**payload)
            extras = {k: v for k, v in data.items() if k not in payload}
            if extras:
                obj.metadata = {**(obj.metadata or {}), **extras}
            return obj

    @dataclass(slots=True)
    class GraphEdge:
        source: str
        target: str
        kind: str = "related"
        weight: float = 1.0
        metadata: dict[str, Any] = field(default_factory=dict)

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "GraphEdge":
            payload = _dc_filter(cls, dict(data))
            obj = cls(**payload)
            extras = {k: v for k, v in data.items() if k not in payload}
            if extras:
                obj.metadata = {**(obj.metadata or {}), **extras}
            return obj

    @dataclass(slots=True)
    class RetrievalResult:
        node_id: str
        score: float
        source: str = "graph"
        metadata: dict[str, Any] = field(default_factory=dict)

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "RetrievalResult":
            payload = _dc_filter(cls, dict(data))
            obj = cls(**payload)
            extras = {k: v for k, v in data.items() if k not in payload}
            if extras:
                obj.metadata = {**(obj.metadata or {}), **extras}
            return obj
