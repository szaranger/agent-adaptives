"""Codebase extraction utilities for building a code knowledge graph."""

from __future__ import annotations

import ast
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from agent_adaptives.common.schemas import GraphEdge, GraphNode

_DEFAULT_IGNORES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}


@dataclass(slots=True)
class ExtractionResult:
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    files_scanned: int = 0


def _relpath(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def _file_id(rel_path: str) -> str:
    return f"file:{rel_path}"


def _symbol_id(kind: str, rel_path: str, name: str, lineno: int | None = None) -> str:
    suffix = f":{lineno}" if lineno is not None else ""
    return f"{kind}:{rel_path}:{name}{suffix}"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        try:
            return path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""


def iter_source_files(root: str | Path, *, extensions: set[str] | None = None) -> Iterable[Path]:
    root_path = Path(root)
    exts = extensions or {".py"}
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_IGNORES and not d.startswith(".")]
        for fn in sorted(filenames):
            path = Path(dirpath) / fn
            if path.suffix.lower() in exts:
                yield path


def _import_targets(node: ast.AST) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name:
                targets.append(alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
        if node.module:
            targets.append(node.module.split(".")[0])
    return targets


def _call_name(node: ast.Call) -> str | None:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = []
        cur = fn
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        parts.reverse()
        return ".".join(parts) if parts else None
    return None


def extract_from_python_file(path: Path, root: Path) -> tuple[list[GraphNode], list[GraphEdge]]:
    rel = _relpath(path, root)
    fid = _file_id(rel)
    text = _read_text(path)
    nodes: list[GraphNode] = [
        GraphNode(id=fid, kind="file", name=path.name, path=rel, metadata={"text": text[:20000]})
    ]
    edges: list[GraphEdge] = []

    try:
        tree = ast.parse(text, filename=rel)
    except Exception:
        return nodes, edges

    symbol_index: dict[str, str] = {}
    # First pass: definitions and imports
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sid = _symbol_id("function", rel, node.name, getattr(node, "lineno", None))
            nodes.append(
                GraphNode(
                    id=sid,
                    kind="function",
                    name=node.name,
                    path=rel,
                    metadata={"lineno": getattr(node, "lineno", None)},
                )
            )
            symbol_index[node.name] = sid
            edges.append(GraphEdge(source=fid, target=sid, kind="defines"))
            edges.append(GraphEdge(source=fid, target=sid, kind="contains"))
        elif isinstance(node, ast.ClassDef):
            sid = _symbol_id("class", rel, node.name, getattr(node, "lineno", None))
            nodes.append(
                GraphNode(
                    id=sid,
                    kind="class",
                    name=node.name,
                    path=rel,
                    metadata={"lineno": getattr(node, "lineno", None)},
                )
            )
            symbol_index[node.name] = sid
            edges.append(GraphEdge(source=fid, target=sid, kind="defines"))
            edges.append(GraphEdge(source=fid, target=sid, kind="contains"))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for target in _import_targets(node):
                mod_id = f"module:{target}"
                nodes.append(GraphNode(id=mod_id, kind="module", name=target))
                edges.append(GraphEdge(source=fid, target=mod_id, kind="imports"))

    # Second pass: calls within known/local symbols (best effort)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = _call_name(node)
        if not called:
            continue
        base = called.split(".")[-1]
        target_id = symbol_index.get(called) or symbol_index.get(base)
        if target_id:
            # approximate caller as file-level for simplicity unless obvious
            edges.append(GraphEdge(source=fid, target=target_id, kind="calls", metadata={"call": called}))

    return nodes, edges


def extract_from_file(path: Path, root: Path) -> tuple[list[GraphNode], list[GraphEdge]]:
    if path.suffix.lower() == ".py":
        return extract_from_python_file(path, root)
    rel = _relpath(path, root)
    fid = _file_id(rel)
    text = _read_text(path)
    return [GraphNode(id=fid, kind="file", name=path.name, path=rel, metadata={"text": text[:20000]})], []


def extract_symbols(root: str | Path, *, extensions: set[str] | None = None) -> ExtractionResult:
    """Extract graph nodes and edges from a codebase root."""
    root_path = Path(root)
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    scanned = 0
    for path in iter_source_files(root_path, extensions=extensions):
        scanned += 1
        n, e = extract_from_file(path, root_path)
        nodes.extend(n)
        edges.extend(e)
    return ExtractionResult(nodes=nodes, edges=edges, files_scanned=scanned)


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:12]
