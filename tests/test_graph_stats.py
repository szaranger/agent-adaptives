import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main
from agent_adaptives.knowledge import CodeKnowledgeGraph


class TestGraphStats(unittest.TestCase):
    def test_graph_stats_api_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
            (d / "b.py").write_text("from a import foo\n\ndef bar():\n    return foo()\n", encoding="utf-8")
            graph = CodeKnowledgeGraph.build(d)
            stats = graph.stats()
            self.assertGreater(stats["nodes"], 0)
            self.assertGreater(stats["edges"], 0)
            self.assertIn("file", stats["node_kinds"])

            gpath = d / "graph.json"
            graph.save(gpath)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["graph-stats", "--graph", str(gpath), "--json"])
            self.assertEqual(code, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["nodes"], stats["nodes"])
            self.assertEqual(out["edges"], stats["edges"])
            self.assertIn("node_kinds", out)
            self.assertIn("edge_kinds", out)


if __name__ == "__main__":
    unittest.main()
