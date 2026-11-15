"""Example: build/query/benchmark a code knowledge graph."""

from __future__ import annotations

from pathlib import Path

from agent_adaptives.knowledge import CodeKnowledgeGraph, benchmark_retrieval, measure_update_cost, retrieve


def main() -> None:
    root = Path("data/codebases/sample_repo")
    if not root.exists():
        print(f"Missing sample repo at {root}")
        return

    graph = CodeKnowledgeGraph.build(root)
    print(f"Built graph: nodes={len(graph.nodes)} edges={len(graph.edges)}")

    results = retrieve("where is request retry implemented", graph, top_k=5)
    print("Top graph results:")
    for r in results:
        print(f"- {r.node_id} score={r.score:.4f}")

    bench = benchmark_retrieval(
        graph,
        queries=[
            {"query": "retry request timeout", "type": "easy", "expected": ["file:client.py"]},
            {"query": "which module triggers network call flow", "type": "multi-hop"},
        ],
        root=root,
        strategies=("graph", "regex", "text"),
        top_k=5,
    )
    print("Benchmark summary:", bench["summary"])

    cost = measure_update_cost(graph, root / "client.py", root=root)
    print("Update cost (single file):", cost)


if __name__ == "__main__":
    main()
