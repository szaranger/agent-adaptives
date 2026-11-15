import json
import tempfile
import unittest
from pathlib import Path

from agent_adaptives.behavior import SkillBox, SkillInducer, load_traces, review_skill
from agent_adaptives.behavior.review import ReviewDecision
from agent_adaptives.common.schemas import SkillDraft, Trace, TraceEvent


class TestBehaviorParsersAndPromotion(unittest.TestCase):
    def test_load_traces_jsonl_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "traces.jsonl"
            rows = [
                {"id": "t1", "task": "x", "success": False, "events": [{"type": "error", "content": "boom"}]},
                {"trace_id": "t2", "messages": [{"role": "user", "content": "hi"}, {"type": "outcome", "content": "ok", "success": True}]},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            traces = load_traces(p)
            self.assertEqual(len(traces), 2)
            self.assertEqual(traces[0].id, "t1")
            self.assertTrue(any(e.type == "error" for e in traces[0].events))
            self.assertEqual(traces[1].id, "t2")
            self.assertEqual(len(traces[1].events), 2)

    def test_load_traces_json_list_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            f1 = tmp / "a.json"
            f1.write_text(json.dumps([{"id": "a1", "events": [{"type": "message", "content": "m"}]}]), encoding="utf-8")
            f2 = tmp / "b.json"
            f2.write_text(json.dumps({"traces": [{"id": "b1", "events": []}, {"id": "b2", "events": []}]}), encoding="utf-8")
            traces = load_traces(tmp)
            ids = {t.id for t in traces}
            self.assertTrue({"a1", "b1", "b2"}.issubset(ids))

    def test_induction_and_skill_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            traces = [Trace(id="t1", task="fix import", success=False, events=[])]
            traces[0].events = [
                TraceEvent(type="error", content="ModuleNotFoundError: No module named foo"),
                TraceEvent(type="fix", content="Install foo and add to deps"),
            ]
            inducer = SkillInducer()
            drafts = inducer.induce(traces)
            self.assertTrue(drafts)
            draft = drafts[0]
            self.assertTrue(draft.steps and draft.source_trace_ids == ["t1"])

            box = SkillBox(Path(d) / "skills")
            skill = review_skill(draft, ReviewDecision(approved=True, reason="validated"))
            self.assertIsNotNone(skill)
            p1 = box.promote(skill)
            self.assertTrue(p1.exists())
            loaded = box.load(skill.name)
            self.assertIsNotNone(loaded)
            self.assertTrue(loaded.approved)

            skill2 = review_skill(
                SkillDraft(name=draft.name, description=draft.description, steps=["s1"]),
                ReviewDecision(True, "v2"),
            )
            self.assertIsNotNone(skill2)
            p2 = box.promote(skill2)
            self.assertNotEqual(p2, p1)


if __name__ == "__main__":
    unittest.main()
