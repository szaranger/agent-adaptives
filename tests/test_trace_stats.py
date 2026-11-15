import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main


class TestTraceStats(unittest.TestCase):
    def test_trace_stats_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["trace-stats", "--traces", "data/traces/sample_traces.jsonl", "--json"])
        self.assertEqual(code, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["total"], 3)
        self.assertIn("success_rate", out)
        self.assertIn("failures", out)


if __name__ == "__main__":
    unittest.main()
