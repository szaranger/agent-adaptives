"""Skill induction from traces."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from agent_adaptives.common.llm import LLMClient
from agent_adaptives.common.schemas import SkillDraft, Trace, TraceEvent


def _slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return text or "induced-skill"


def _event_text(event: TraceEvent) -> str:
    parts = [event.type, event.content]
    for k in ("tool", "tool_name", "name", "error", "result", "fix", "resolution"):
        v = event.metadata.get(k)
        if v is None:
            continue
        parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
    return " ".join(p for p in parts if p)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        # Split bullet/line formatted text.
        items = [re.sub(r"^[\-*\d\.\)\s]+", "", ln).strip() for ln in value.splitlines()]
        return [i for i in items if i]
    return [str(value).strip()]


class SkillInducer:
    """Draft skills from observed agent traces using heuristics and optional LLM refinement."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    def induce(self, traces: Sequence[Trace]) -> list[SkillDraft]:
        groups = self._group_traces(traces)
        drafts: list[SkillDraft] = []
        for key, group in groups.items():
            draft = self._draft_for_group(key, group)
            drafts.append(self._maybe_refine_with_llm(draft, group))
        return drafts

    def _group_traces(self, traces: Sequence[Trace]) -> dict[str, list[Trace]]:
        groups: dict[str, list[Trace]] = {}
        for trace in traces:
            key = self._derive_key(trace)
            groups.setdefault(key, []).append(trace)
        return groups

    def _derive_key(self, trace: Trace) -> str:
        for ev in trace.events:
            if ev.type == "error":
                text = _event_text(ev).lower()
                for token in ("import", "timeout", "permission", "assert", "typeerror", "not found", "syntax"):
                    if token in text:
                        return token.replace(" ", "-")
                words = re.findall(r"[a-z0-9_]+", text)
                if words:
                    return "-".join(words[:3])
        if trace.task:
            words = re.findall(r"[a-z0-9_]+", trace.task.lower())
            if words:
                return "-".join(words[:3])
        return "general"

    def _draft_for_group(self, key: str, traces: Sequence[Trace]) -> SkillDraft:
        error_msgs: list[str] = []
        fixes: list[str] = []
        tools: list[str] = []
        tasks: list[str] = []
        for trace in traces:
            if trace.task:
                tasks.append(trace.task)
            for ev in trace.events:
                if ev.type == "error" and ev.content:
                    error_msgs.append(ev.content.strip())
                if ev.type == "fix" and ev.content:
                    fixes.append(ev.content.strip())
                tool = ev.metadata.get("tool") or ev.metadata.get("tool_name")
                if ev.type == "tool_call" and tool:
                    tools.append(str(tool))

        common_errors = [msg for msg, _ in Counter(error_msgs).most_common(3)]
        common_fixes = [msg for msg, _ in Counter(fixes).most_common(5)]
        common_tools = [t for t, _ in Counter(tools).most_common(5)]

        name = _slugify(f"handle-{key}")
        trigger = tasks[0] if tasks else f"When encountering repeated '{key}' failures"
        description = (
            f"Handle recurring {key} issues observed in agent traces by applying known fixes "
            f"and verification steps."
        )

        steps: list[str] = []
        if common_errors:
            steps.append(f"Identify the failure pattern: {common_errors[0]}")
        if common_tools:
            steps.append(f"Inspect prior tool usage/context: {', '.join(common_tools)}")
        if common_fixes:
            steps.extend([f"Apply fix: {fix}" for fix in common_fixes[:3]])
        steps.append("Re-run the failing step and verify the error is resolved.")
        if not steps:
            steps = ["Analyze the trace, apply the observed fix, and verify success."]

        guardrails = [
            "Preserve evidence from traces (error messages, tool results) before changing behavior.",
            "Do not mark the skill effective until a previously failing scenario passes.",
        ]
        rationale_parts = []
        if common_errors:
            rationale_parts.append(f"common errors: {common_errors[:2]}")
        if common_fixes:
            rationale_parts.append(f"common fixes: {common_fixes[:2]}")
        rationale = "; ".join(rationale_parts) or None

        return SkillDraft(
            name=name,
            description=description,
            trigger=trigger,
            steps=steps,
            guardrails=guardrails,
            source_trace_ids=[t.id for t in traces],
            rationale=rationale,
        )

    def _maybe_refine_with_llm(self, draft: SkillDraft, traces: Sequence[Trace]) -> SkillDraft:
        if self.llm is None:
            return draft

        prompt = self._build_prompt(draft, traces)
        try:
            response = self.llm.generate(prompt)
        except Exception:
            return draft

        data = _extract_json_object(getattr(response, "text", "") or "")
        if not data:
            return draft

        merged = draft.to_dict() if hasattr(draft, "to_dict") else draft.model_dump()  # type: ignore[attr-defined]
        for key in ("name", "description", "trigger", "rationale"):
            if isinstance(data.get(key), str) and data[key].strip():
                merged[key] = data[key].strip()
        for key in ("steps", "guardrails", "source_trace_ids"):
            values = _coerce_str_list(data.get(key))
            if values:
                merged[key] = values
        try:
            return SkillDraft.from_dict(merged) if hasattr(SkillDraft, "from_dict") else SkillDraft.model_validate(merged)  # type: ignore[attr-defined]
        except Exception:
            return draft

    def _build_prompt(self, draft: SkillDraft, traces: Sequence[Trace]) -> str:
        trace_summaries = []
        for t in traces[:5]:
            errs = [e.content for e in t.events if e.type == "error" and e.content][:2]
            fixes = [e.content for e in t.events if e.type == "fix" and e.content][:2]
            trace_summaries.append({"id": t.id, "task": t.task, "success": t.success, "errors": errs, "fixes": fixes})
        draft_dict = draft.to_dict() if hasattr(draft, "to_dict") else draft.model_dump()  # type: ignore[attr-defined]
        return (
            "Refine this candidate skill for reuse by an AI agent. Return ONLY a JSON object with keys: "
            "name, description, trigger, steps, guardrails, rationale, source_trace_ids.\n\n"
            f"Candidate draft:\n{json.dumps(draft_dict, ensure_ascii=False, indent=2)}\n\n"
            f"Trace summaries:\n{json.dumps(trace_summaries, ensure_ascii=False, indent=2)}"
        )
