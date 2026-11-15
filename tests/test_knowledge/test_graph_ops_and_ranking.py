import tempfile
import unittest
from pathlib import Path

from agent_adaptives.knowledge import CodeKnowledgeGraph, benchmark_retrieval, regex_search, retrieve, text_search
from agent_adaptives.knowledge.extract import ExtractionResult, extract_from_file, extract_symbols


def _write_sample_repo(root: Path) -> None:
    (root / "service.py").write_text(
        "def fetch_data(url):\n"
        "    if 'timeout' in url:\n"
        "        raise TimeoutError('request timed out')\n"
        "    return {'items': [1]}\n",
        encoding="utf-8",
    )
    (root / "client.py").write_text(
        "from service import fetch_data\n\n"
        "def request_with_retry(url, retries=3):\n"
        "    for _ in range(retries):\n"
        "        try:\n"
        "            return fetch_data(url)\n"
        "        except TimeoutError:\n"
        "            continue\n"
        "    raise TimeoutError('timeout')\n",
        encoding="utf-8",
    )
    (root / "app.py").write_text(
        "from client import request_with_retry\n\n"
        "def run(url):\n    return request_with_retry(url)\n",
        encoding="utf-8",
    )


class TestKnowledgeGraphOpsAndRanking(unittest.TestCase):
    def test_graph_build_dedupe_and_incremental_update(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_sample_repo(root)
            graph = CodeKnowledgeGraph.build(root)
            self.assertTrue(any(n.path == "client.py" and n.kind == "file" for n in graph.nodes.values()))
            self.assertGreater(len(graph.nodes), 0)
            self.assertGreater(len(graph.edges), 0)
            n_before, e_before = len(graph.nodes), len(graph.edges)

            extraction = extract_symbols(root)
            stats = graph.update_from_extraction(extraction)
            self.assertEqual(stats["nodes_after"], n_before)
            self.assertEqual(stats["edges_after"], e_before)

            (root / "client.py").write_text(
                "from service import fetch_data\n\n"
                "def request_with_retry(url, retries=5):\n    return fetch_data(url)\n",
                encoding="utf-8",
            )
            removed = graph.remove_nodes_by_path("client.py")
            self.assertGreater(removed, 0)
            n, e = extract_from_file(root / "client.py", root)
            graph.update_from_extraction(ExtractionResult(nodes=n, edges=e))
            self.assertTrue(any(n.path == "client.py" for n in graph.nodes.values()))

    def test_retrieval_ranking_and_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_sample_repo(root)
            graph = CodeKnowledgeGraph.build(root)

            g = retrieve("request retry timeout fetch_data", graph, top_k=5)
            self.assertTrue(g)
            self.assertGreaterEqual(g[0].score, g[-1].score)
            top_ids = [r.node_id for r in g[:3]]
            self.assertTrue(any("client.py" in nid or "service.py" in nid or "app.py" in nid for nid in top_ids))

            rx = regex_search("request_with_retry", root, top_k=5)
            tx = text_search("request retry timeout", root, top_k=5)
            self.assertTrue(rx and rx[0].source == "regex")
            self.assertTrue(tx and tx[0].source == "text")
            self.assertTrue(any("client.py" in r.node_id for r in rx))

            bench = benchmark_retrieval(
                graph,
                queries=[{"query": "request_with_retry", "type": "easy", "expected": ["file:client.py"]}],
                root=root,
                strategies=("graph", "regex", "text"),
                top_k=5,
            )
            self.assertIn("summary", bench)
            self.assertEqual(bench["summary"]["graph"]["queries"], 1)


if __name__ == "__main__":
    unittest.main()

    def test_baseline_ids_and_benchmark_matching(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_sample_repo(root)
            graph = CodeKnowledgeGraph.build(root)

            rx = regex_search("request_with_retry", root, top_k=5)
            tx = text_search("request_with_retry", root, top_k=5)
            self.assertTrue(rx and tx)
            self.assertEqual(rx[0].node_id, "file:client.py")
            self.assertTrue(any(r.node_id == "file:client.py" for r in tx))

            bench = benchmark_retrieval(
                graph,
                queries=[{"query": "request_with_retry", "type": "easy", "expected": ["file:client.py"]}],
                root=root,
                strategies=("graph", "regex", "text"),
                top_k=5,
            )
            self.assertEqual(bench["summary"]["regex"]["avg_hit@k"], 1.0)
            self.assertEqual(bench["summary"]["text"]["avg_hit@k"], 1.0)
