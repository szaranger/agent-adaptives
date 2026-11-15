"""Deduplication and canonicalization helpers for graph entities."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from agent_adaptives.common.schemas import GraphEdge, GraphNode


def _node_key(node: GraphNode) -> tuple[str, str, str | None, str]:
    path = (node.path or "").replace("\\", "/")
    return (node.kind, path, node.name, node.id)


def dedupe_nodes(nodes: Iterable[GraphNode]) -> list[GraphNode]:
    """Merge duplicate nodes by stable identity, preferring richer metadata."""
    merged: dict[str, GraphNode] = {}
    for node in nodes:
        if node.id in merged:
            existing = merged[node.id]
            meta = dict(existing.metadata)
            meta.update(node.metadata or {})
            existing.metadata = meta
            if not existing.path and node.path:
                existing.path = node.path
            if not existing.name and node.name:
                existing.name = node.name
        else:
            # copy-like via reconstruction to avoid external mutation issues
            merged[node.id] = GraphNode(
                id=node.id,
                kind=node.kind,
                name=node.name,
                path=node.path,
                metadata=dict(node.metadata or {}),
            )
    # Secondary pass: if different IDs but identical semantic key, keep first-seen canonical by id sort
    by_semantic: dict[tuple[str, str, str], str] = {}
    canonical: dict[str, GraphNode] = {}
    for node in sorted(merged.values(), key=lambda n: n.id):
        sem = (node.kind, (node.path or ""), node.name)
        if sem in by_semantic:
            target_id = by_semantic[sem]
            meta = dict(canonical[target_id].metadata)
            meta.update(node.metadata)
            canonical[target_id].metadata = meta
        else:
            by_semantic[sem] = node.id
            canonical[node.id] = node
    return list(canonical.values())


def dedupe_edges(edges: Iterable[GraphEdge], valid_node_ids: set[str] | None = None) -> list[GraphEdge]:
    """Collapse duplicate edges and sum weights."""
    agg: dict[tuple[str, str, str], GraphEdge] = {}
    for edge in edges:
        if valid_node_ids is not None and (edge.source not in valid_node_ids or edge.target not in valid_node_ids):
            continue
        key = (edge.source, edge.target, edge.kind)
        if key in agg:
            agg[key].weight += float(edge.weight)
            meta = dict(agg[key].metadata)
            meta.update(edge.metadata or {})
            agg[key].metadata = meta
        else:
            agg[key] = GraphEdge(
                source=edge.source,
                target=edge.target,
                kind=edge.kind,
                weight=float(edge.weight),
                metadata=dict(edge.metadata or {}),
            )
    return list(agg.values())


def canonicalize_graph(nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]) -> tuple[list[GraphNode], list[GraphEdge]]:
    nodes_out = dedupe_nodes(nodes)
    node_ids = {n.id for n in nodes_out}
    edges_out = dedupe_edges(edges, valid_node_ids=node_ids)
    return nodes_out, edges_out
