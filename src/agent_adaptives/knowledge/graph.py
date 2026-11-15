"""Code knowledge graph container, persistence, and incremental updates."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from agent_adaptives.common.schemas import GraphEdge, GraphNode
from .dedupe import canonicalize_graph
from .extract import ExtractionResult, extract_symbols


class CodeKnowledgeGraph:
    """In-memory directed multi-relational graph for code entities."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self._out: dict[str, list[GraphEdge]] = defaultdict(list)
        self._in: dict[str, list[GraphEdge]] = defaultdict(list)
        self.root: str | None = None

    def add_node(self, node: GraphNode) -> None:
        if node.id in self.nodes:
            existing = self.nodes[node.id]
            meta = dict(existing.metadata)
            meta.update(node.metadata or {})
            existing.metadata = meta
            if not existing.name and node.name:
                existing.name = node.name
            if not existing.path and node.path:
                existing.path = node.path
            return
        self.nodes[node.id] = node

    def add_edge(self, edge: GraphEdge) -> None:
        self.edges.append(edge)
        self._out[edge.source].append(edge)
        self._in[edge.target].append(edge)

    def rebuild_adjacency(self) -> None:
        self._out = defaultdict(list)
        self._in = defaultdict(list)
        for e in self.edges:
            self._out[e.source].append(e)
            self._in[e.target].append(e)

    def neighbors(self, node_id: str, outgoing: bool = True, incoming: bool = True) -> list[str]:
        nbrs: list[str] = []
        if outgoing:
            nbrs.extend(e.target for e in self._out.get(node_id, []))
        if incoming:
            nbrs.extend(e.source for e in self._in.get(node_id, []))
        return nbrs

    def build_from_extraction(self, extraction: ExtractionResult, *, root: str | None = None) -> "CodeKnowledgeGraph":
        nodes, edges = canonicalize_graph(extraction.nodes, extraction.edges)
        self.nodes = {n.id: n for n in nodes}
        self.edges = list(edges)
        self.rebuild_adjacency()
        if root is not None:
            self.root = str(root)
        return self

    @classmethod
    def build(cls, root: str | Path, **extract_kwargs) -> "CodeKnowledgeGraph":
        extraction = extract_symbols(root, **extract_kwargs)
        return cls().build_from_extraction(extraction, root=str(root))

    def remove_nodes_by_path(self, path: str) -> int:
        to_remove = {nid for nid, n in self.nodes.items() if n.path == path}
        if not to_remove:
            return 0
        for nid in to_remove:
            self.nodes.pop(nid, None)
        self.edges = [e for e in self.edges if e.source not in to_remove and e.target not in to_remove]
        self.rebuild_adjacency()
        return len(to_remove)

    def update_from_extraction(self, extraction: ExtractionResult) -> dict[str, int]:
        """Append/merge extraction results (incremental update)."""
        before_n, before_e = len(self.nodes), len(self.edges)
        for n in extraction.nodes:
            self.add_node(n)
        for e in extraction.edges:
            self.add_edge(e)
        nodes, edges = canonicalize_graph(self.nodes.values(), self.edges)
        self.nodes = {n.id: n for n in nodes}
        self.edges = list(edges)
        self.rebuild_adjacency()
        return {
            "nodes_before": before_n,
            "edges_before": before_e,
            "nodes_after": len(self.nodes),
            "edges_after": len(self.edges),
        }

    def to_dict(self) -> dict:
        def _dump(obj):
            if hasattr(obj, "to_dict"):
                return obj.to_dict()
            if hasattr(obj, "model_dump"):
                return obj.model_dump(mode="json")  # type: ignore[attr-defined]
            if hasattr(obj, "dict"):
                return obj.dict()  # type: ignore[attr-defined]
            from dataclasses import asdict

            return asdict(obj)

        return {
            "root": self.root,
            "nodes": [_dump(n) for n in self.nodes.values()],
            "edges": [_dump(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CodeKnowledgeGraph":
        g = cls()
        g.root = data.get("root")
        for nd in data.get("nodes", []):
            if hasattr(GraphNode, "from_dict"):
                n = GraphNode.from_dict(nd)  # type: ignore[attr-defined]
            elif hasattr(GraphNode, "model_validate"):
                n = GraphNode.model_validate(nd)  # type: ignore[attr-defined]
            else:
                n = GraphNode(**nd)
            g.nodes[n.id] = n
        for ed in data.get("edges", []):
            if hasattr(GraphEdge, "from_dict"):
                e = GraphEdge.from_dict(ed)  # type: ignore[attr-defined]
            elif hasattr(GraphEdge, "model_validate"):
                e = GraphEdge.model_validate(ed)  # type: ignore[attr-defined]
            else:
                e = GraphEdge(**ed)
            g.edges.append(e)
        g.rebuild_adjacency()
        return g

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CodeKnowledgeGraph":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def node_text(self, node_id: str) -> str:
        n = self.nodes.get(node_id)
        if not n:
            return ""
        parts = [n.id, n.kind, n.name, n.path or "", json.dumps(n.metadata, ensure_ascii=False, sort_keys=True)]
        return "\n".join(parts)

    def stats(self) -> dict:
        """Return summary statistics for the graph."""
        from collections import Counter

        node_kinds = Counter(n.kind for n in self.nodes.values())
        edge_kinds = Counter(e.kind for e in self.edges)
        node_count = len(self.nodes)
        edge_count = len(self.edges)
        avg_out_degree = (sum(len(v) for v in self._out.values()) / node_count) if node_count else 0.0
        top_out = sorted(
            ((nid, len(self._out.get(nid, []))) for nid in self.nodes),
            key=lambda x: x[1],
            reverse=True,
        )[:10]
        return {
            "root": self.root,
            "nodes": node_count,
            "edges": edge_count,
            "node_kinds": dict(node_kinds),
            "edge_kinds": dict(edge_kinds),
            "avg_out_degree": avg_out_degree,
            "top_out_degree": [{"node_id": nid, "out_degree": deg} for nid, deg in top_out if deg > 0],
        }
