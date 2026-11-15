"""Anchor search + personalized PageRank retrieval over code graphs."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Iterable

from agent_adaptives.common.schemas import RetrievalResult
from .graph import CodeKnowledgeGraph

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Tokenize text, splitting snake_case/camel-ish boundaries for matching."""
    if not text:
        return []
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    normalized = normalized.replace("_", " ")
    return [t.lower() for t in _TOKEN_RE.findall(normalized)]


def _tf_vector(text: str) -> Counter[str]:
    return Counter(_tokenize(text))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _node_search_text(graph: CodeKnowledgeGraph, node_id: str) -> str:
    node = graph.nodes[node_id]
    try:
        meta = json.dumps(node.metadata, ensure_ascii=False, sort_keys=True)
    except Exception:
        meta = str(node.metadata)
    return " ".join([node.name or "", node.path or "", node.kind or "", meta])


def similarity_search(query: str, graph: CodeKnowledgeGraph, top_k: int = 5) -> list[RetrievalResult]:
    qv = _tf_vector(query)
    scored: list[RetrievalResult] = []
    for nid in graph.nodes:
        text = _node_search_text(graph, nid)
        score = _cosine(qv, _tf_vector(text))
        if score > 0:
            scored.append(
                RetrievalResult(
                    node_id=nid,
                    score=float(score),
                    source="graph",
                    metadata={"stage": "anchor"},
                )
            )
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored[:top_k]


def _personalized_pagerank(
    graph: CodeKnowledgeGraph,
    seeds: dict[str, float],
    *,
    alpha: float = 0.85,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> dict[str, float]:
    nodes = list(graph.nodes.keys())
    if not nodes:
        return {}
    n = len(nodes)
    idx = {nid: i for i, nid in enumerate(nodes)}

    # personalization vector
    p = [0.0] * n
    total_seed = sum(seeds.values()) or 1.0
    for nid, w in seeds.items():
        if nid in idx:
            p[idx[nid]] = w / total_seed
    if sum(p) == 0:
        p = [1.0 / n] * n

    # build adjacency (undirected-ish traversal using in/out)
    nbrs: dict[str, list[str]] = {nid: [] for nid in nodes}
    for e in graph.edges:
        if e.source in nbrs and e.target in nbrs:
            nbrs[e.source].append(e.target)
            nbrs[e.target].append(e.source)

    rank = [1.0 / n] * n
    for _ in range(max_iter):
        new_rank = [(1 - alpha) * pv for pv in p]
        dangling_mass = 0.0
        for i, nid in enumerate(nodes):
            outs = nbrs.get(nid, [])
            if not outs:
                dangling_mass += rank[i]
                continue
            share = alpha * rank[i] / len(outs)
            for nb in outs:
                j = idx[nb]
                new_rank[j] += share
        if dangling_mass:
            add = alpha * dangling_mass
            for j in range(n):
                new_rank[j] += add * p[j]
        diff = sum(abs(new_rank[i] - rank[i]) for i in range(n))
        rank = new_rank
        if diff < tol:
            break
    return {nid: rank[i] for nid, i in idx.items()}


def retrieve(
    query: str,
    graph: CodeKnowledgeGraph,
    top_k: int = 10,
    *,
    anchor_k: int = 5,
    alpha: float = 0.85,
) -> list[RetrievalResult]:
    """Two-step retrieval: similarity anchors + personalized PageRank traversal."""
    anchors = similarity_search(query, graph, top_k=anchor_k)
    if not anchors:
        return []
    seeds = {a.node_id: max(a.score, 1e-6) for a in anchors}
    pr = _personalized_pagerank(graph, seeds, alpha=alpha)

    # Blend anchor similarity and graph proximity
    anchor_scores = {a.node_id: a.score for a in anchors}
    max_pr = max(pr.values()) if pr else 1.0
    results: list[RetrievalResult] = []
    for nid, pr_score in pr.items():
        a = anchor_scores.get(nid, 0.0)
        blended = 0.55 * a + 0.45 * (pr_score / max_pr if max_pr else 0.0)
        if blended <= 0:
            continue
        results.append(
            RetrievalResult(
                node_id=nid,
                score=float(blended),
                source="graph",
                metadata={
                    "anchor_score": a,
                    "pagerank": pr_score,
                    "is_anchor": nid in anchor_scores,
                },
            )
        )
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]
