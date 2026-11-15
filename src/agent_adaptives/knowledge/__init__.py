"""Knowledge adaptation: code knowledge graph construction and retrieval."""

from .baseline import regex_search, text_search
from .benchmark import benchmark_retrieval, measure_update_cost
from .dedupe import canonicalize_graph, dedupe_edges, dedupe_nodes
from .extract import ExtractionResult, extract_symbols
from .graph import CodeKnowledgeGraph
from .retrieval import retrieve, similarity_search

__all__ = [
    "CodeKnowledgeGraph",
    "ExtractionResult",
    "extract_symbols",
    "dedupe_nodes",
    "dedupe_edges",
    "canonicalize_graph",
    "retrieve",
    "similarity_search",
    "regex_search",
    "text_search",
    "benchmark_retrieval",
    "measure_update_cost",
]
