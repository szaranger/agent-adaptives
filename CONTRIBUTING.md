# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

```bash
ruff check .
ruff format .
python -m unittest discover -s tests -p "test*.py"  # or pytest
python -m compileall src examples tests scripts
PYTHONPATH=src python3 scripts/validate.py
```

## Guidelines

- Keep core logic in `src/agent_adaptives/`; examples/scripts should stay thin wrappers.
- Add or update tests for behavior, knowledge, and model changes.
- Prefer dependency-light defaults; gate heavy ML/provider deps behind optional extras (`[llm]`, `[graph]`, `[hf]`).
- Do not commit secrets or large model weights; use `.env`/env vars and external artifacts.
- Generated skill/report artifacts may be produced by examples/validation; clean or update them intentionally.
