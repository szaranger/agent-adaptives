"""Benchmark utilities for graph retrieval vs lexical baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .baseline import regex_search, text_search
from .extract import extract_from_file
from .graph import CodeKnowledgeGraph
from .retrieval import retrieve


def _ids(results) -> list[str]:
    return [r.node_id for r in results]


def _normalize_id(value: str) -> str:
    v = (value or "").replace("\\", "/")
    if v.startswith("file:"):
        v = v[5:]
    return v.lstrip("./")


def _matches_expected(result_id: str, expected_id: str) -> bool:
    if not result_id or not expected_id:
        return False
    if result_id == expected_id:
        return True
    r = _normalize_id(result_id)
    e = _normalize_id(expected_id)
    if not r or not e:
        return False
    if r == e or r.endswith("/" + e) or e.endswith("/" + r) or r.endswith(e) or e.endswith(r):
        return True
    return Path(r).name == Path(e).name and Path(e).name != ""


def _hit_at_k(results, expected: Sequence[str], k: int) -> float:
    if not expected:
        return 0.0
    got = _ids(results)[:k]
    return 1.0 if any(_matches_expected(g, e) for g in got for e in expected) else 0.0


def _recall_at_k(results, expected: Sequence[str], k: int) -> float:
    if not expected:
        return 0.0
    got = _ids(results)[:k]
    matched = 0
    for e in expected:
        if any(_matches_expected(g, e) for g in got):
            matched += 1
    return matched / len(expected)


def _run_strategy(name: str, query: str, graph: CodeKnowledgeGraph, root: str | Path, top_k: int):
    start = time.perf_counter()
    if name == "graph":
        results = retrieve(query, graph, top_k=top_k)
    elif name == "regex":
        results = regex_search(query, root, top_k=top_k)
    elif name == "text":
        results = text_search(query, root, top_k=top_k)
    else:
        raise ValueError(f"Unknown strategy: {name}")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return results, elapsed_ms


def benchmark_retrieval(
    graph: CodeKnowledgeGraph,
    queries: Sequence[dict[str, Any] | str],
    *,
    root: str | Path | None = None,
    strategies: Sequence[str] = ("graph", "regex", "text"),
    top_k: int = 10,
) -> dict[str, Any]:
    """Benchmark retrieval strategies on labeled or unlabeled queries.

    Query items may be strings or dicts like:
      {"query": "...", "type": "easy|multi-hop", "expected": ["node_id", ...]}
    """
    root_path = Path(root or graph.root or ".")
    per_query: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for item in queries:
        if isinstance(item, str):
            q = item
            qtype = "unknown"
            expected: list[str] = []
        else:
            q = str(item.get("query", ""))
            qtype = str(item.get("type", "unknown"))
            expected = list(item.get("expected", []) or [])
        row: dict[str, Any] = {"query": q, "type": qtype, "expected": expected, "results": {}}
        for strat in strategies:
            results, elapsed = _run_strategy(strat, q, graph, root_path, top_k)
            row["results"][strat] = {
                "elapsed_ms": elapsed,
                "count": len(results),
                "hit@k": _hit_at_k(results, expected, top_k) if expected else None,
                "recall@k": _recall_at_k(results, expected, top_k) if expected else None,
                "ids": _ids(results),
            }
        per_query.append(row)

    for strat in strategies:
        rows = [r["results"][strat] for r in per_query]
        latencies = [r["elapsed_ms"] for r in rows]
        labeled = [r for r in rows if r["hit@k"] is not None]
        summary[strat] = {
            "avg_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
            "queries": len(rows),
            "avg_hit@k": (sum(r["hit@k"] for r in labeled) / len(labeled)) if labeled else None,
            "avg_recall@k": (sum(r["recall@k"] for r in labeled) / len(labeled)) if labeled else None,
        }

    return {"summary": summary, "queries": per_query}


def measure_update_cost(graph: CodeKnowledgeGraph, file_path: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    """Measure incremental update cost for a single file re-extraction."""
    root_path = Path(root or graph.root or ".")
    p = Path(file_path)
    rel = str(p.relative_to(root_path)) if p.is_absolute() else str(p)
    removed = graph.remove_nodes_by_path(rel)
    start = time.perf_counter()
    new_nodes, new_edges = extract_from_file(root_path / rel, root_path)
    from .dedupe import canonicalize_graph

    # merge with existing
    nodes = list(graph.nodes.values()) + new_nodes
    edges = list(graph.edges) + new_edges
    nodes, edges = canonicalize_graph(nodes, edges)
    graph.nodes = {n.id: n for n in nodes}
    graph.edges = list(edges)
    graph.rebuild_adjacency()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "path": rel,
        "removed_nodes": removed,
        "elapsed_ms": elapsed_ms,
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "files_scanned_equivalent": 1,
    }
