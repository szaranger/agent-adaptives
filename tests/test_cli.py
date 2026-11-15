import json
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

# Ensure src on path for direct runs
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main
from agent_adaptives.behavior.skill_box import SkillBox
from agent_adaptives.common.schemas import Skill


class TestCLI(unittest.TestCase):
    def test_info(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["info"])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("agent-adaptives", out)

    def test_route_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["route", "--query", "Could you please rewrite this politely?", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["target"], "adapter")

    def test_model_generate_route_and_compare(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["model-generate", "--prompt", "Could you please rewrite this politely?", "--mode", "route", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["target"], "adapter")
        self.assertIn("text", data)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["model-generate", "--prompt", "Explain PageRank", "--mode", "compare", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "compare")
        self.assertIn("base", data)
        self.assertIn("adapter", data)

    def test_model_analyze(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([
                "model-analyze",
                "--stats", "data/model/training_stats.json",
                "--quantization", "data/model/quantization.json",
                "--json",
            ])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("training", data)
        self.assertIn("quantization", data)
        self.assertEqual(data["training"]["num_points"], 5)

    def test_graph_benchmark_with_queries(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "bench.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main([
                    "graph-benchmark",
                    "--root", "data/codebases/sample_repo",
                    "--queries", "data/queries/sample_benchmark_queries.json",
                    "--out", str(out),
                ])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("summary", report)
            self.assertIn("graph", report["summary"])

    def test_skills_list_and_context(self):
        with tempfile.TemporaryDirectory() as d:
            box = SkillBox(d)
            box.promote(Skill(name="demo-skill", description="Demo", steps=["Do thing"], approved=True))
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["skills", "--skills-dir", d, "--json"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(len(data["skills"]), 1)
            self.assertEqual(data["skills"][0]["name"], "demo-skill")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["skills", "--skills-dir", d, "--context"])
            self.assertEqual(code, 0)
            self.assertIn("demo-skill", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
