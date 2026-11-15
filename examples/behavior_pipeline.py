"""Example: trace -> skill induction -> review -> promotion pipeline."""

from __future__ import annotations

from pathlib import Path

from agent_adaptives.behavior import SkillBox, SkillInducer, auto_review, evaluate_skill_effect, review_skill
from agent_adaptives.behavior.traces import load_traces
from agent_adaptives.common.config import Settings


def main() -> None:
    settings = Settings()
    settings.ensure_directories()

    traces_path = Path("data/traces/sample_traces.jsonl")
    if not traces_path.exists():
        print(f"Missing sample traces at {traces_path}. Add traces to run the full demo.")
        return

    traces = load_traces(traces_path)
    print(f"Loaded {len(traces)} trace(s)")

    inducer = SkillInducer()
    drafts = inducer.induce(traces)
    print(f"Induced {len(drafts)} draft skill(s)")

    box = SkillBox(settings.skills_dir)
    for draft in drafts:
        decision = auto_review(draft)
        skill = review_skill(draft, decision)
        if skill is None:
            print(f"Rejected: {draft.name} - {decision.reason}")
            continue
        path = box.promote(skill)
        print(f"Promoted: {skill.name} -> {path}")

    baseline = evaluate_skill_effect(traces)
    print("Baseline summary:", baseline["baseline"])


if __name__ == "__main__":
    main()
