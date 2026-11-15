"""Command-line interface for agent-adaptives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(prog="agent-adaptives", description="Adaptive AI agents toolkit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Show library status and version")

    p_induce = sub.add_parser("induce", help="Run skill induction from traces")
    p_induce.add_argument("--traces", required=True, help="Path to trace JSON/JSONL file or directory")
    p_induce.add_argument("--out", required=True, help="Output JSONL path for skill drafts")
    p_induce.add_argument("--use-llm", action="store_true", help="Use configured LLM for refinement (if available)")

    p_review = sub.add_parser("review", help="Review and optionally promote proposed skills")
    p_review.add_argument("--drafts", required=True, help="Path to skill drafts JSON/JSONL")
    p_review.add_argument("--skills-dir", default="skills", help="Skill Box directory")
    p_review.add_argument("--auto-approve", action="store_true", help="Auto-approve valid drafts (non-interactive)")
    p_review.add_argument("--interactive", action="store_true", help="Prompt for approve/reject per draft")

    p_gbuild = sub.add_parser("graph-build", help="Build a code knowledge graph from a codebase")
    p_gbuild.add_argument("--root", required=True, help="Source code root to index")
    p_gbuild.add_argument("--out", required=True, help="Output graph JSON path")
    p_gbuild.add_argument("--ext", action="append", default=None, help="File extension to include (e.g. .py). Repeatable")

    p_gquery = sub.add_parser("graph-query", help="Query a code knowledge graph or compare baselines")
    p_gquery.add_argument("--graph", required=True, help="Path to graph JSON")
    p_gquery.add_argument("--query", required=True, help="Query string")
    p_gquery.add_argument("--root", default=None, help="Code root for baseline strategies (defaults to graph root)")
    p_gquery.add_argument("--top-k", type=int, default=10, help="Number of results")
    p_gquery.add_argument("--strategy", choices=["graph", "regex", "text"], default="graph")

    p_route = sub.add_parser("route", help="Route a query to base or adapted model")
    p_route.add_argument("--query", required=True, help="Input query/prompt to route")
    p_route.add_argument("--base-label", default="base", help="Label for base target")
    p_route.add_argument("--adapter-label", default="adapter", help="Label for adapter target")
    p_route.add_argument("--default-target", choices=["base", "adapter"], default="base")
    p_route.add_argument("--json", action="store_true", help="Emit JSON decision")

    p_bench = sub.add_parser("graph-benchmark", help="Benchmark graph retrieval vs baselines on a codebase")
    p_bench.add_argument("--root", required=True, help="Codebase root to index and benchmark")
    p_bench.add_argument("--out", default=None, help="Optional output JSON path for benchmark report")
    p_bench.add_argument("--queries", default=None, help="Optional path to JSON queries file (list or {queries:[...]})")
    p_bench.add_argument("--top-k", type=int, default=5, help="Top-k for retrieval metrics")
    p_bench.add_argument("--ext", action="append", default=None, help="File extension filter (repeatable)")

    p_skills = sub.add_parser("skills", help="List promoted skills or render Skill Box context")
    p_skills.add_argument("--skills-dir", default="skills", help="Skill Box directory")
    p_skills.add_argument("--name", action="append", default=None, help="Skill name to include (repeatable)")
    p_skills.add_argument("--context", action="store_true", help="Print combined skill context instead of listing paths")
    p_skills.add_argument("--json", action="store_true", help="Emit JSON output")

    sub.add_parser("validate", help="Run end-to-end validation workflow on sample data (repo checkout)")
    return parser


def _build_llm_client_from_settings():
    """Best-effort LLM client from settings; returns None if unavailable."""
    try:
        from agent_adaptives.common.config import Settings
    except Exception:
        return None
    try:
        settings = Settings()
    except Exception:
        settings = None

    provider = (getattr(settings, "llm_provider", None) or "openai").lower()
    model = getattr(settings, "llm_model", None) or "gpt-4o-mini"
    if provider == "echo":
        from agent_adaptives.common.llm import EchoLLMClient

        client = EchoLLMClient()
        client.model = model
        return client

    if provider == "openai":
        try:
            from openai import OpenAI  # type: ignore
        except Exception:
            return None
        try:
            client = OpenAI()
        except Exception:
            return None

        from agent_adaptives.common.llm import LLMResponse

        class _OpenAIChatClient:
            def __init__(self, c, m):
                self._client = c
                self.model = m

            def generate(self, prompt: str, **kwargs):
                resp = self._client.chat.completions.create(
                    model=kwargs.get("model", self.model),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=kwargs.get("temperature", 0),
                )
                text = ""
                try:
                    text = resp.choices[0].message.content or ""
                except Exception:
                    text = str(resp)
                return LLMResponse(text=text, model=getattr(resp, "model", self.model), raw=resp)

        return _OpenAIChatClient(client, model)
    return None


def _load_drafts(path: str | Path):
    from agent_adaptives.common.schemas import SkillDraft

    p = Path(path)
    items = []
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    else:
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "drafts" in obj:
            obj = obj["drafts"]
        items = obj if isinstance(obj, list) else [obj]

    drafts = []
    for item in items:
        if hasattr(SkillDraft, "from_dict"):
            drafts.append(SkillDraft.from_dict(item))
        else:
            drafts.append(SkillDraft.model_validate(item))  # type: ignore[attr-defined]
    return drafts


def _load_benchmark_queries(path: str | Path | None, graph) -> list[dict]:
    """Load benchmark queries from JSON or derive simple defaults from graph nodes."""
    if path:
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "queries" in obj:
            obj = obj["queries"]
        if isinstance(obj, list):
            out = []
            for item in obj:
                if isinstance(item, str):
                    out.append({"query": item, "type": "unknown", "expected": []})
                elif isinstance(item, dict):
                    out.append(item)
            return out
        return []

    # Auto-generate lightweight queries from symbol/file names.
    queries: list[dict] = []
    for node in list(getattr(graph, "nodes", {}).values())[:12]:
        name = getattr(node, "name", "") or ""
        path = getattr(node, "path", None) or getattr(node, "id", "")
        kind = getattr(node, "kind", "")
        if kind in {"function", "class"} and name:
            expected = [f"file:{path}"] if path else []
            queries.append({"query": name, "type": "easy", "expected": expected})
        elif kind == "file" and name:
            stem = Path(name).stem
            queries.append({"query": stem, "type": "easy", "expected": [getattr(node, "id", f"file:{path}")]} )
    # ensure at least one generic query
    if not queries:
        queries = [{"query": "main function", "type": "unknown", "expected": []}]
    return queries[:8]


def _write_drafts(drafts, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for d in drafts:
            payload = d.to_dict() if hasattr(d, "to_dict") else d.model_dump(mode="json")  # type: ignore[attr-defined]
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in {None, "info"}:
        from . import __version__

        print(f"agent-adaptives v{__version__}")
        print("Layers available: behavior (trace->skill induction/review/skill box), "
              "knowledge (code graph + anchor/PageRank retrieval + baselines), "
              "model (inference/routing/analysis)")
        return 0

    if args.command == "induce":
        from agent_adaptives.behavior.induction import SkillInducer
        from agent_adaptives.behavior.traces import load_traces

        traces = load_traces(args.traces)
        llm = None
        if getattr(args, "use_llm", False):
            llm = _build_llm_client_from_settings()
            if llm is None:
                print("Warning: --use-llm requested but no LLM client is configured/available; using heuristic induction.")
        inducer = SkillInducer(llm=llm)
        drafts = inducer.induce(traces)
        out = _write_drafts(drafts, args.out)
        print(f"Wrote {len(drafts)} skill draft(s) to {out}")
        return 0

    if args.command == "review":
        from agent_adaptives.behavior.review import auto_review, interactive_review, review_skill
        from agent_adaptives.behavior.skill_box import SkillBox

        drafts = _load_drafts(args.drafts)
        box = SkillBox(args.skills_dir)
        promoted = 0
        rejected = 0
        for draft in drafts:
            current = box.load(draft.name)
            if args.interactive:
                decision = interactive_review(draft, current=current)
            elif args.auto_approve:
                decision = auto_review(draft)
            else:
                print("Specify --interactive or --auto-approve for review.")
                return 2
            skill = review_skill(draft, decision)
            if skill is None:
                rejected += 1
                print(f"Rejected: {draft.name} ({decision.reason})")
                continue
            path = box.promote(skill)
            promoted += 1
            print(f"Promoted: {draft.name} -> {path}")
        print(f"Review complete. promoted={promoted} rejected={rejected}")
        return 0

    if args.command == "graph-build":
        from agent_adaptives.knowledge import CodeKnowledgeGraph

        exts = set(args.ext) if args.ext else None
        graph = CodeKnowledgeGraph.build(args.root, extensions=exts)
        out = graph.save(args.out)
        print(f"Built graph: nodes={len(graph.nodes)} edges={len(graph.edges)} -> {out}")
        return 0

    if args.command == "graph-query":
        from agent_adaptives.knowledge import CodeKnowledgeGraph, regex_search, retrieve, text_search

        graph = CodeKnowledgeGraph.load(args.graph)
        root = args.root or graph.root or "."
        if args.strategy == "graph":
            results = retrieve(args.query, graph, top_k=args.top_k)
        elif args.strategy == "regex":
            results = regex_search(args.query, root, top_k=args.top_k)
        else:
            results = text_search(args.query, root, top_k=args.top_k)
        for r in results:
            payload = r.to_dict() if hasattr(r, "to_dict") else r.model_dump(mode="json")  # type: ignore[attr-defined]
            print(json.dumps(payload, ensure_ascii=False))
        return 0

    if args.command == "route":
        from agent_adaptives.model import ModelRouter

        default_target = args.adapter_label if args.default_target == "adapter" else args.base_label
        router = ModelRouter(
            rules=ModelRouter.default_rules(adapter_target=args.adapter_label),
            default_target=default_target,
            base_target=args.base_label,
            adapter_target=args.adapter_label,
        )
        decision = router.route(args.query)
        if args.json:
            print(json.dumps({
                "target": decision.target,
                "reason": decision.reason,
                "matched_rule": decision.matched_rule,
                "score": decision.score,
                "metadata": decision.metadata,
            }, ensure_ascii=False))
        else:
            print(f"target={decision.target}")
            print(f"reason={decision.reason}")
            if decision.matched_rule:
                print(f"matched_rule={decision.matched_rule}")
        return 0

    if args.command == "graph-benchmark":
        from agent_adaptives.knowledge import CodeKnowledgeGraph, benchmark_retrieval

        exts = set(args.ext) if getattr(args, "ext", None) else None
        graph = CodeKnowledgeGraph.build(args.root, extensions=exts)
        queries = _load_benchmark_queries(args.queries, graph)
        report = benchmark_retrieval(graph, queries, root=args.root, top_k=args.top_k)
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote benchmark report -> {outp}")
        print(json.dumps(report.get("summary", {}), indent=2, ensure_ascii=False))
        return 0

    if args.command == "skills":
        from agent_adaptives.behavior.skill_box import SkillBox

        box = SkillBox(args.skills_dir)
        names = args.name if args.name else None
        if args.context:
            text = box.as_context(names=names)
            if args.json:
                print(json.dumps({"skills_dir": str(box.root), "names": names, "context": text}, ensure_ascii=False))
            else:
                print(text)
            return 0

        if names:
            items = []
            for name in names:
                path = box.get_latest_path(name)
                skill = box.load(name)
                items.append({
                    "name": name,
                    "version": getattr(skill, "version", None) if skill else None,
                    "path": str(path) if path else None,
                    "approved": getattr(skill, "approved", None) if skill else None,
                })
        else:
            items = []
            for name in box.list_skill_names():
                path = box.get_latest_path(name)
                skill = box.load(name)
                items.append({
                    "name": name,
                    "version": getattr(skill, "version", None) if skill else None,
                    "path": str(path) if path else None,
                    "approved": getattr(skill, "approved", None) if skill else None,
                })

        if args.json:
            print(json.dumps({"skills_dir": str(box.root), "skills": items}, ensure_ascii=False, indent=2))
        else:
            if not items:
                print(f"No skills found in {box.root}")
            for item in items:
                print(f"{item['name']}\tv{item.get('version')}\t{item.get('path')}")
        return 0

    if args.command == "validate":
        return run_validation()

    print(f"Command '{args.command}' is scaffolded but not implemented yet.")
    return 2


def main_induce(argv: list[str] | None = None) -> int:
    return main(["induce", *(argv or sys.argv[1:])])


def main_review(argv: list[str] | None = None) -> int:
    return main(["review", *(argv or sys.argv[1:])])


def main_graph_build(argv: list[str] | None = None) -> int:
    return main(["graph-build", *(argv or sys.argv[1:])])


def main_graph_query(argv: list[str] | None = None) -> int:
    return main(["graph-query", *(argv or sys.argv[1:])])


def main_route(argv: list[str] | None = None) -> int:
    return main(["route", *(argv or sys.argv[1:])])


def main_graph_benchmark(argv: list[str] | None = None) -> int:
    return main(["graph-benchmark", *(argv or sys.argv[1:])])


def main_validate(argv: list[str] | None = None) -> int:
    return main(["validate", *(argv or sys.argv[1:])])


def main_skills(argv: list[str] | None = None) -> int:
    return main(["skills", *(argv or sys.argv[1:])])


def run_validation(*, root: str | Path | None = None, python: str | None = None) -> int:
    """Run end-to-end validation on sample repo data (expects repo layout)."""
    import os
    import subprocess
    import tempfile

    root_path = Path(root) if root is not None else Path.cwd()
    py = python or sys.executable
    env = os.environ.copy()
    src = str(root_path / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def _run(cmd: list[str]) -> None:
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=root_path, env=env, check=True)

    # Core CLI/script flows on sample data
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        _run([py, "scripts/induce_skills.py", "--traces", "data/traces/sample_traces.jsonl", "--out", str(tdir / "drafts.jsonl")])
        _run([py, "-m", "agent_adaptives.cli", "review", "--drafts", str(tdir / "drafts.jsonl"), "--skills-dir", str(tdir / "skills"), "--auto-approve"])
        _run([py, "scripts/build_graph.py", "--root", "data/codebases/sample_repo", "--out", str(tdir / "graph.json")])
        _run([py, "scripts/query_graph.py", "--graph", str(tdir / "graph.json"), "--query", "request retry timeout", "--root", "data/codebases/sample_repo", "--top-k", "3"])
        qpath = root_path / "data/queries/sample_benchmark_queries.json"
        bench_cmd = [py, "scripts/benchmark_graph.py", "--root", "data/codebases/sample_repo", "--out", str(tdir / "benchmark.json")]
        if qpath.exists():
            bench_cmd += ["--queries", str(qpath)]
        _run(bench_cmd)
        _run([py, "scripts/route_query.py", "--query", "Could you please rewrite this politely?", "--json"])

    # Examples (produce promoted skills/demo outputs)
    _run([py, "examples/behavior_pipeline.py"])
    _run([py, "examples/knowledge_graph_pipeline.py"])
    _run([py, "examples/model_routing_demo.py"])

    # Reproducible benchmark/report artifact in repo
    report_path = root_path / "skills/reports/benchmark_sample_repo.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    bench_repo = [py, "scripts/benchmark_graph.py", "--root", "data/codebases/sample_repo", "--out", str(report_path)]
    if qpath.exists():
        bench_repo += ["--queries", str(qpath)]
    _run(bench_repo)

    # Unit tests
    _run([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test*.py"])

    print("\nVALIDATION_OK")
    print("Artifacts: skills/* (promoted skills), skills/reports/benchmark_sample_repo.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
