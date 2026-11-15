"""Lexical/regex retrieval baselines over source files."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

from agent_adaptives.common.schemas import RetrievalResult
from .extract import _DEFAULT_IGNORES, _read_text

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    normalized = normalized.replace("_", " ")
    return [t.lower() for t in _TOKEN_RE.findall(normalized)]


def _iter_files(root: str | Path, extensions: set[str] | None = None) -> Iterable[Path]:
    root_path = Path(root)
    exts = extensions
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_IGNORES and not d.startswith(".")]
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if exts and p.suffix.lower() not in exts:
                continue
            yield p


def _display_id(path: Path, root: str | Path) -> str:
    root_path = Path(root)
    try:
        rel = path.relative_to(root_path)
        return f"file:{rel.as_posix()}"
    except Exception:
        return f"file:{path}"


def regex_search(query: str, root: str | Path, *, top_k: int = 10, extensions: set[str] | None = None) -> list[RetrievalResult]:
    try:
        pattern = re.compile(query, flags=re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(query), flags=re.IGNORECASE)

    results: list[RetrievalResult] = []
    for path in _iter_files(root, extensions=extensions):
        text = _read_text(path)
        if not text:
            continue
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        score = float(len(matches))
        results.append(
            RetrievalResult(
                node_id=_display_id(path, root),
                score=score,
                source="regex",
                metadata={"path": str(path), "matches": len(matches)},
            )
        )
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]


def text_search(query: str, root: str | Path, *, top_k: int = 10, extensions: set[str] | None = None) -> list[RetrievalResult]:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    results: list[RetrievalResult] = []
    for path in _iter_files(root, extensions=extensions):
        text = _read_text(path)
        if not text:
            continue
        doc_tokens = _tokenize(text)
        if not doc_tokens:
            continue
        counts = {}
        for t in doc_tokens:
            counts[t] = counts.get(t, 0) + 1
        hits = sum(counts.get(tok, 0) for tok in set(q_tokens))
        if hits <= 0:
            continue
        results.append(
            RetrievalResult(
                node_id=_display_id(path, root),
                score=float(hits),
                source="text",
                metadata={"path": str(path), "token_hits": hits},
            )
        )
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]
