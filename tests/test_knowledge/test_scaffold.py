import tempfile
import unittest
from pathlib import Path

from agent_adaptives.common.schemas import GraphEdge, GraphNode
from agent_adaptives.knowledge import (
    CodeKnowledgeGraph,
    benchmark_retrieval,
    measure_update_cost,
    regex_search,
    retrieve,
    text_search,
)


class TestKnowledgeScaffold(unittest.TestCase):
    def test_graph_schema_basic(self) -> None:
        node = GraphNode(id="f1", kind="file", name="main.py", path="src/main.py")
        edge = GraphEdge(source="f1", target="f2", kind="imports")
        self.assertEqual(node.kind, "file")
        self.assertEqual(edge.kind, "imports")
        self.assertEqual(edge.weight, 1.0)

    def test_build_retrieve_and_update_graph(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "service.py").write_text("def fetch_data(x):\n    return x\n", encoding="utf-8")
            (root / "client.py").write_text(
                "from service import fetch_data\n\n"
                "def request_with_retry(x):\n    return fetch_data(x)\n",
                encoding="utf-8",
            )
            (root / "app.py").write_text(
                "from client import request_with_retry\n\n"
                "def run(x):\n    return request_with_retry(x)\n",
                encoding="utf-8",
            )

            graph = CodeKnowledgeGraph.build(root)
            self.assertTrue(any(n.path == "client.py" for n in graph.nodes.values()))
            self.assertGreater(len(graph.edges), 0)

            results = retrieve("request retry fetch data", graph, top_k=5)
            self.assertTrue(results)
            self.assertTrue(all(r.source == "graph" for r in results))

            rx = regex_search("request_with_retry", root, top_k=5)
            tx = text_search("request retry", root, top_k=5)
            self.assertTrue(rx and tx)

            bench = benchmark_retrieval(
                graph,
                queries=[{"query": "request_with_retry", "type": "easy", "expected": ["file:client.py"]}],
                root=root,
                strategies=("graph", "regex", "text"),
                top_k=5,
            )
            self.assertIn("summary", bench)
            self.assertIn("graph", bench["summary"])

            (root / "client.py").write_text(
                "from service import fetch_data\n\n"
                "def request_with_retry(x):\n    # updated\n    return fetch_data(x)\n",
                encoding="utf-8",
            )
            cost = measure_update_cost(graph, root / "client.py", root=root)
            self.assertGreaterEqual(cost["elapsed_ms"], 0)
            self.assertGreater(cost["nodes"], 0)


if __name__ == "__main__":
    unittest.main()
