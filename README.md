# agent-adaptives

Python library for building adaptive AI agents across three layers:

- **Behavior adaptation:** trace-to-skill induction, human-in-the-loop review, and a promotable Skill Box.
- **Knowledge adaptation:** code knowledge graph construction and retrieval (anchor + PageRank) with lexical baselines.
- **Model adaptation:** base/adapter inference utilities, query routing, and training/quantization analysis helpers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"         # base + tests/lint
# optional extras
pip install -e ".[llm]"         # LLM provider clients (e.g. OpenAI)
pip install -e ".[graph]"       # graph utilities (networkx, optional)
pip install -e ".[hf]"          # transformers/peft/torch/accelerate for real model inference
```

Environment/config (see `.env.example`): `AGENT_ADAPTIVES_LLM_PROVIDER`, `AGENT_ADAPTIVES_LLM_MODEL`,
`OPENAI_API_KEY`/`HF_TOKEN`, `AGENT_ADAPTIVES_BASE_MODEL`, `AGENT_ADAPTIVES_ADAPTER_MODEL`,
`AGENT_ADAPTIVES_DATA_DIR`, `AGENT_ADAPTIVES_SKILLS_DIR`.

## Layout

- `src/agent_adaptives/` — library source (`common/`, `behavior/`, `knowledge/`, `model/`, `cli.py`)
- `scripts/` — runnable CLIs (`induce_skills.py`, `review_skills.py`, `list_skills.py`, `build_graph.py`, `query_graph.py`, `benchmark_graph.py`, `route_query.py`, `analyze_model.py`, `generate_model.py`, `validate.py`)
- `examples/` — end-to-end pipeline demos
- `data/` — sample inputs/artifacts
  - `traces/sample_traces.jsonl` — example agent traces
  - `codebases/sample_repo/` — sample codebase for graph build/query/benchmarks
  - `prompts/skill_induction.txt` — induction prompt template
  - `model/training_stats.json`, `model/quantization.json` — sample training/quantization artifacts
- `skills/` — promoted skill artifacts and generated reports (e.g. `skills/reports/*.json`)
- `tests/` — smoke/unit tests for parsers, graph ops/retrieval ranking, skill promotion, and router rules/CLI behavior

## Data preparation

- **Traces:** JSON/JSONL (or directory) of trace records/events (`id`, `task`, `success`, `events` with
  `message|tool_call|tool_result|error|fix|outcome`). See `data/traces/sample_traces.jsonl`.
- **Codebase:** point graph build/query at any source root; sample at `data/codebases/sample_repo/`.
- **Model artifacts (optional):** provide training stats/loss history and quantization/model-size metadata
  as JSON for analysis helpers (samples in `data/model/`).

## Workflows (run in order)

1. **Behavior adaptation (analyze → induce → review → promote):**
   - `PYTHONPATH=src python3 scripts/trace_stats.py --traces data/traces/sample_traces.jsonl --json`
   - `PYTHONPATH=src python3 scripts/induce_skills.py --traces data/traces/sample_traces.jsonl --out /tmp/drafts.jsonl`
   - `PYTHONPATH=src python3 -m agent_adaptives.cli review --drafts /tmp/drafts.jsonl --skills-dir skills --auto-approve` (or `--interactive`)
   - Or run `PYTHONPATH=src python3 examples/behavior_pipeline.py` to produce promoted skills in `skills/`.
2. **Knowledge adaptation (build → query/stats/update/benchmark):**
   - `PYTHONPATH=src python3 scripts/build_graph.py --root data/codebases/sample_repo --out /tmp/graph.json`
   - `PYTHONPATH=src python3 scripts/query_graph.py --graph /tmp/graph.json --query "request retry timeout" --root data/codebases/sample_repo --top-k 5`
   - `PYTHONPATH=src python3 scripts/graph_stats.py --graph /tmp/graph.json --json`
   - `PYTHONPATH=src python3 scripts/update_graph.py --graph /tmp/graph.json --file data/codebases/sample_repo/client.py --json`
   - `PYTHONPATH=src python3 scripts/benchmark_graph.py --root data/codebases/sample_repo --queries data/queries/sample_benchmark_queries.json --out /tmp/benchmark.json`
   - Or run `PYTHONPATH=src python3 examples/knowledge_graph_pipeline.py` for build/query/benchmark/update demo.
3. **Model adaptation (route + generate/compare/analyze):**
   - `PYTHONPATH=src python3 scripts/route_query.py --query "Could you please rewrite this politely?" --json`
   - `PYTHONPATH=src python3 scripts/generate_model.py --prompt "Could you please rewrite this politely?" --mode route --json` (simulated by default; use `--backend hf --base-model ... [--adapter-model ...]` for real models)
   - `PYTHONPATH=src python3 scripts/analyze_model.py --stats data/model/training_stats.json --quantization data/model/quantization.json --json`
   - Run `PYTHONPATH=src python3 examples/model_routing_demo.py` to demo base-vs-adapter routing/comparison and read sample training/quantization artifacts.

## CLI & scripts

Unified CLI: `python -m agent_adaptives <info|induce|review|skills|trace-stats|graph-build|graph-query|graph-stats|graph-update|graph-benchmark|route|model-analyze|model-generate|validate> ...` (or `python -m agent_adaptives.cli ...`)  
Scripts (repo-local, no install required): `scripts/induce_skills.py`, `scripts/review_skills.py`, `scripts/list_skills.py`, `scripts/trace_stats.py`, `scripts/build_graph.py`, `scripts/query_graph.py`, `scripts/graph_stats.py`, `scripts/update_graph.py`, `scripts/benchmark_graph.py`, `scripts/route_query.py`, `scripts/analyze_model.py`, `scripts/generate_model.py` (same args as corresponding subcommands), and `scripts/validate.py` for end-to-end validation/artifact generation.  
Installed console entrypoints: `agent-adaptives`, `agent-adaptives-induce`, `agent-adaptives-review`, `agent-adaptives-skills`, `agent-adaptives-trace-stats`, `agent-adaptives-graph-build`, `agent-adaptives-graph-query`, `agent-adaptives-graph-stats`, `agent-adaptives-graph-update`, `agent-adaptives-graph-benchmark`, `agent-adaptives-route`, `agent-adaptives-model-analyze`, `agent-adaptives-model-generate`, `agent-adaptives-validate`.

Examples: `python -m agent_adaptives skills --skills-dir skills` or `... skills --context` to inspect/render promoted Skill Box contents.

## Swapping LLMs and models

- **Skill induction LLM:** implement/provide an `LLMClient` (see `src/agent_adaptives/common/llm.py`) and pass to `SkillInducer(llm=...)`; configure provider/model via env (`AGENT_ADAPTIVES_LLM_PROVIDER`, `AGENT_ADAPTIVES_LLM_MODEL`, API keys) or `Settings`. CLI `induce --use-llm` will attempt to use configured provider (OpenAI when installed/configured, or `echo`) with graceful fallback to heuristic induction.
- **Inference models/adapters:** use `HFTextGenerationRunner(model_name, adapter_name=..., load_in_4bit=...)` for real HF/PEFT base+LoRA (install `[hf]`), or custom runners implementing `.generate(prompt)` / `TextGenerator`; defaults/fallbacks are dependency-free echo/template runners for demos/tests.
- **Routing:** customize `ModelRouter` rules/targets to map query classes (e.g. polite/tone, domain tasks) to base vs specific adapters.

## Library quick start

```python
from agent_adaptives.common.config import Settings
from agent_adaptives.common.schemas import Trace
from agent_adaptives.model import ModelRouter

settings = Settings()
trace = Trace(id="t1", events=[])
decision = ModelRouter().route("Could you please rewrite this politely?")
```

## Development & validation

```bash
ruff check .
ruff format .
pytest  # or: python -m unittest discover -s tests -p "test*.py"
python -m compileall src examples tests scripts  # fallback/syntax check
PYTHONPATH=src python3 scripts/validate.py        # end-to-end: scripts/examples/tests + artifacts
# or: python -m agent_adaptives validate [--skip-examples] [--skip-tests]
```

Validation produces reproducible artifacts: promoted skills in `skills/` and benchmark/report outputs in `skills/reports/benchmark_sample_repo.json`. Generated versioned skill/report files are gitignored (keeps sample `.gitkeep` placeholders).

## Release

- Version: `src/agent_adaptives/__init__.py` (`__version__`) and `pyproject.toml`.
- Docs: update `CHANGELOG.md` and `README.md` for user-facing changes.
- Checks: run tests/compile/validation (see above). Build with `python -m build` (if installed). CI: `.github/workflows/ci.yml`.
- Package metadata includes `py.typed` and sdist sources/scripts/examples/tests/data.
