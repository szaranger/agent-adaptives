"""Before/after evaluation helpers for promoted skills."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agent_adaptives.common.schemas import Skill, Trace
from .traces import trace_has_failures


@dataclass(slots=True)
class ScenarioOutcome:
    trace: Trace
    success: bool


def trace_success(trace: Trace) -> bool:
    if trace.success is not None:
        return bool(trace.success)
    if trace_has_failures(trace):
        return False
    for ev in reversed(trace.events):
        if ev.type == "outcome":
            val = ev.metadata.get("success")
            if isinstance(val, bool):
                return val
            if ev.content.lower() in {"success", "ok", "passed"}:
                return True
            if ev.content.lower() in {"fail", "failed", "error"}:
                return False
    # If no explicit outcome, assume success when no error events exist.
    return True


def summarize_traces(traces: Sequence[Trace]) -> dict[str, Any]:
    total = len(traces)
    successes = sum(1 for t in traces if trace_success(t))
    failures = total - successes
    rate = (successes / total) if total else 0.0
    return {
        "total": total,
        "successes": successes,
        "failures": failures,
        "success_rate": rate,
    }


Runner = Callable[[Sequence[Trace], Skill | None], Sequence[Trace]]


def evaluate_skill_effect(
    traces: Sequence[Trace],
    skill: Skill | None = None,
    *,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs with-skill outcomes.

    If `runner` is provided, it is called as `runner(traces, None)` for baseline and
    `runner(traces, skill)` for the adapted run and should return resulting traces.
    Without a runner, this returns baseline summary only.
    """
    baseline = list(traces)
    baseline_summary = summarize_traces(baseline)
    if runner is None or skill is None:
        return {"baseline": baseline_summary, "with_skill": None, "delta_success_rate": None}

    adapted = list(runner(traces, skill))
    adapted_summary = summarize_traces(adapted)
    delta = adapted_summary["success_rate"] - baseline_summary["success_rate"]
    return {
        "baseline": baseline_summary,
        "with_skill": adapted_summary,
        "delta_success_rate": delta,
        "resolved_failure_count": max(0, baseline_summary["failures"] - adapted_summary["failures"]),
    }


# Backward-compatible scaffold name
def evaluate_skill(skill: Skill, traces: list[Trace]) -> dict[str, float | int]:
    result = evaluate_skill_effect(traces, skill)
    baseline = result["baseline"]
    return {
        "total": int(baseline["total"]),
        "successes": int(baseline["successes"]),
        "failures": int(baseline["failures"]),
    }
