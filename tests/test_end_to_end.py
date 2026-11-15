import json
import tempfile
import unittest
from pathlib import Path

from agent_adaptives.behavior import SkillBox, SkillInducer, auto_review, load_traces, review_skill
from agent_adaptives.knowledge import CodeKnowledgeGraph, retrieve
from agent_adaptives.model import ModelRouter


class TestEndToEnd(unittest.TestCase):
    def test_behavior_to_skill_box(self) -> None:
        traces = load_traces("data/traces/sample_traces.jsonl")
        drafts = SkillInducer().induce(traces)
        self.assertTrue(drafts)
        with tempfile.TemporaryDirectory() as d:
            box = SkillBox(d)
            promoted = 0
            for draft in drafts:
                skill = review_skill(draft, auto_review(draft))
                if skill:
                    box.promote(skill)
                    promoted += 1
            self.assertGreater(promoted, 0)
            self.assertTrue(box.list_skills())

    def test_knowledge_build_and_query(self) -> None:
        graph = CodeKnowledgeGraph.build("data/codebases/sample_repo")
        self.assertGreater(len(graph.nodes), 0)
        results = retrieve("request retry timeout", graph, top_k=3)
        self.assertTrue(results)
        self.assertTrue(any("client.py" in r.node_id or "service.py" in r.node_id for r in results))

    def test_model_routing(self) -> None:
        router = ModelRouter()
        self.assertEqual(router.route("Could you please rewrite this politely?").target, "adapter")
        self.assertEqual(router.route("Explain graph traversal").target, "base")


if __name__ == "__main__":
    unittest.main()
