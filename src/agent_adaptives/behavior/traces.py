"""Trace ingestion and normalization utilities."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from agent_adaptives.common.schemas import Trace, TraceEvent


def _coerce_event(data: Any) -> TraceEvent:
    if isinstance(data, TraceEvent):
        return data
    if isinstance(data, str):
        return TraceEvent(content=data)
    if not isinstance(data, dict):
        return TraceEvent(content=str(data))

    payload = dict(data)
    if "type" not in payload:
        # Heuristic mapping for common trace formats.
        if payload.get("error"):
            payload["type"] = "error"
        elif payload.get("tool") or payload.get("tool_name") or payload.get("name") and "args" in payload:
            payload["type"] = "tool_call"
        elif payload.get("result") is not None and ("tool" in payload or "tool_call_id" in payload):
            payload["type"] = "tool_result"
        elif payload.get("fix") or payload.get("resolution"):
            payload["type"] = "fix"
        elif "success" in payload or "outcome" in payload:
            payload["type"] = "outcome"
        else:
            payload["type"] = "message"

    content = payload.get("content")
    if content is None:
        for key in ("message", "text", "error", "result", "fix", "resolution", "outcome"):
            if key in payload and payload[key] is not None:
                val = payload[key]
                content = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                break
    if content is None:
        content = ""

    metadata = dict(payload.get("metadata", {}))
    for k, v in payload.items():
        if k not in {"type", "content", "metadata", "timestamp", "message", "text"}:
            metadata.setdefault(k, v)

    return TraceEvent(
        type=payload.get("type", "message"),
        content=str(content),
        metadata=metadata,
        timestamp=payload.get("timestamp"),
    )


def normalize_trace(data: Any, *, default_id: str | None = None) -> Trace:
    """Normalize a raw trace object into a `Trace`."""
    if isinstance(data, Trace):
        return data
    if isinstance(data, list):
        return Trace(id=default_id or "trace", events=[_coerce_event(e) for e in data])
    if not isinstance(data, dict):
        return Trace(id=default_id or "trace", events=[_coerce_event(data)])

    if "events" in data or "messages" in data or "steps" in data:
        raw_events = data.get("events") or data.get("messages") or data.get("steps") or []
        events = [_coerce_event(e) for e in raw_events]
        trace_id = str(data.get("id") or data.get("trace_id") or default_id or "trace")
        metadata = dict(data.get("metadata", {}))
        for k, v in data.items():
            if k not in {"id", "trace_id", "task", "success", "events", "messages", "steps", "metadata"}:
                metadata.setdefault(k, v)
        return Trace(
            id=trace_id,
            task=data.get("task") or data.get("goal"),
            success=data.get("success"),
            events=events,
            metadata=metadata,
        )

    # Single-event dict fallback.
    return Trace(id=default_id or str(data.get("id", "trace")), events=[_coerce_event(data)])


def _iter_jsonl(path: Path) -> Iterator[Trace]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield normalize_trace(obj, default_id=f"{path.stem}-{i}")


def load_traces(path: str | Path) -> list[Trace]:
    """Load traces from `.json`, `.jsonl`, or a directory containing them."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    if p.is_dir():
        traces: list[Trace] = []
        for child in sorted(p.iterdir()):
            if child.suffix.lower() in {".json", ".jsonl"}:
                traces.extend(load_traces(child))
        return traces

    if p.suffix.lower() == ".jsonl":
        return list(_iter_jsonl(p))

    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        # Either a list of traces or a list of events.
        if obj and isinstance(obj[0], dict) and ("events" in obj[0] or "messages" in obj[0] or "steps" in obj[0] or "id" in obj[0]):
            return [normalize_trace(item, default_id=f"{p.stem}-{i}") for i, item in enumerate(obj, start=1)]
        return [normalize_trace(obj, default_id=p.stem)]

    if isinstance(obj, dict) and "traces" in obj and isinstance(obj["traces"], list):
        return [normalize_trace(item, default_id=f"{p.stem}-{i}") for i, item in enumerate(obj["traces"], start=1)]

    return [normalize_trace(obj, default_id=p.stem)]


def save_traces(traces: Iterable[Trace], path: str | Path) -> Path:
    """Save traces as JSONL (one normalized trace per line)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for trace in traces:
            if hasattr(trace, "to_dict"):
                payload = trace.to_dict()  # type: ignore[attr-defined]
            else:
                payload = trace.model_dump(mode="json")  # type: ignore[attr-defined]
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return p


def iter_events(trace: Trace) -> Iterable[TraceEvent]:
    """Iterate over trace events."""
    return iter(trace.events)


def trace_has_failures(trace: Trace) -> bool:
    if trace.success is False:
        return True
    return any(e.type in {"error"} or e.metadata.get("success") is False for e in trace.events)
