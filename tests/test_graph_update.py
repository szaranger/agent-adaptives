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


class TestGraphUpdate(unittest.TestCase):
    def test_graph_update_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "app.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
            graph = CodeKnowledgeGraph.build(root)
            gpath = root / "graph.json"
            graph.save(gpath)

            (root / "app.py").write_text("def foo():\n    return 2\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["graph-update", "--graph", str(gpath), "--file", "app.py", "--root", str(root), "--json"])
            self.assertEqual(code, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["path"], "app.py")
            self.assertIn("nodes", out)
            self.assertTrue(gpath.exists())


if __name__ == "__main__":
    unittest.main()
