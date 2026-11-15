"""Human-in-the-loop skill review and enhancement utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import unified_diff
from typing import Any

from agent_adaptives.common.schemas import Skill, SkillDraft


@dataclass(slots=True)
class ReviewDecision:
    approved: bool
    reason: str = ""
    reviewer: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def review_skill(draft: SkillDraft, decision: ReviewDecision) -> Skill | None:
    """Convert an approved draft into a Skill, or return None if rejected."""
    if not decision.approved:
        return None
    return Skill(
        name=draft.name,
        description=draft.description,
        trigger=draft.trigger,
        steps=list(draft.steps),
        guardrails=list(draft.guardrails),
        approved=True,
        approved_reason=decision.reason or None,
        metadata={"reviewer": decision.reviewer, **decision.metadata} if decision.reviewer else dict(decision.metadata),
    )


def _skill_to_text(skill: Skill | SkillDraft) -> str:
    data = skill.to_dict() if hasattr(skill, "to_dict") else skill.model_dump()  # type: ignore[attr-defined]
    lines = [
        f"name: {data.get('name','')}",
        f"description: {data.get('description','')}",
        f"trigger: {data.get('trigger','')}",
        "steps:",
        *[f"- {s}" for s in data.get("steps", [])],
        "guardrails:",
        *[f"- {g}" for g in data.get("guardrails", [])],
    ]
    return "\n".join(lines) + "\n"


def diff_skills(current: Skill | None, proposed: SkillDraft | Skill) -> str:
    """Return a unified diff between current and proposed skill content."""
    current_text = _skill_to_text(current) if current is not None else ""
    proposed_text = _skill_to_text(proposed)
    current_name = getattr(current, "name", "none") if current else "none"
    proposed_name = getattr(proposed, "name", "proposed")
    return "".join(
        unified_diff(
            current_text.splitlines(keepends=True),
            proposed_text.splitlines(keepends=True),
            fromfile=f"current/{current_name}",
            tofile=f"proposed/{proposed_name}",
        )
    )


def auto_review(draft: SkillDraft, *, require_steps: bool = True) -> ReviewDecision:
    """Simple non-interactive review policy for scripts/tests."""
    if require_steps and not draft.steps:
        return ReviewDecision(approved=False, reason="Draft has no actionable steps")
    if not draft.description:
        return ReviewDecision(approved=False, reason="Draft description is missing")
    return ReviewDecision(approved=True, reason="Auto-approved: draft contains required fields")


def interactive_review(
    draft: SkillDraft,
    *,
    current: Skill | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> ReviewDecision:
    """CLI-friendly interactive review prompt for approving or rejecting a draft."""
    output_fn("\n=== Skill Draft Review ===")
    output_fn(f"Name: {draft.name}")
    output_fn(f"Description: {draft.description}")
    if draft.trigger:
        output_fn(f"Trigger: {draft.trigger}")
    if draft.steps:
        output_fn("Steps:")
        for s in draft.steps:
            output_fn(f"  - {s}")
    if draft.guardrails:
        output_fn("Guardrails:")
        for g in draft.guardrails:
            output_fn(f"  - {g}")
    if draft.rationale:
        output_fn(f"Rationale: {draft.rationale}")

    if current is not None:
        d = diff_skills(current, draft)
        if d.strip():
            output_fn("\n--- Diff vs current skill ---")
            output_fn(d.rstrip())

    answer = input_fn("Approve this skill? [y/N]: ").strip().lower()
    approved = answer in {"y", "yes"}
    reason = input_fn("Reason (optional): ").strip()
    reviewer = input_fn("Reviewer (optional): ").strip() or None
    return ReviewDecision(approved=approved, reason=reason, reviewer=reviewer)
