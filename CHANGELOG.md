# Changelog

## 0.1.12

- Expanded `validate` workflow to smoke-test newer CLI/scripts: `trace-stats`, `graph-stats`, `graph-update`, and `skills` listing.

## 0.1.11

- Added `graph-update` CLI command/script/entrypoint for incrementally re-indexing a changed file into a saved code knowledge graph (via `measure_update_cost`).

## 0.1.10

- Added `trace-stats` CLI command/script/entrypoint for summarizing trace success/failure rates from trace datasets.

## 0.1.9

- Added `graph-stats` CLI command/script/entrypoint and `CodeKnowledgeGraph.stats()` for inspecting saved graph node/edge counts and kinds.

## 0.1.8

- Added CLI smoke tests covering `info`, `route`, `model-generate`, `model-analyze`, `graph-benchmark`, and `skills` commands.

## 0.1.7

- Enhanced `validate` command/script (`run_validation`) with `--skip-examples` and `--skip-tests`, and added smoke checks for model generation and model artifact analysis when available.
- Minor docs fixes for scripts/workflows.

## 0.1.6

- Added `model-generate` CLI command/script/entrypoint for routed/base/adapter/compare generation with simulated runners by default and optional HF backend.

## 0.1.5

- Added `model-analyze` CLI command/script/entrypoint to summarize training and quantization artifacts (and optional model size comparison) from provided JSON/JSONL/CSV inputs.

## 0.1.4

- Added `skills` CLI command/script/entrypoint to list promoted skills and render Skill Box context.
- Made schema deserialization and Skill Box loading tolerant of unknown/extra fields and non-skill artifacts (e.g. reports dirs), improving forward compatibility.

## 0.1.3

- Added `validate` CLI command and `agent-adaptives-validate` entrypoint; refactored `scripts/validate.py` to use shared `run_validation` workflow (uses sample benchmark queries when available).

## 0.1.2

- Normalized baseline retrieval IDs to root-relative paths (e.g. `file:client.py`) for consistency with graph nodes.
- Improved benchmark expected-match logic to handle equivalent file ID/path forms, enabling accurate hit/recall comparisons across strategies.

## 0.1.1

- Added `graph-benchmark` CLI/script/console entrypoint with query-file support and auto-generated default queries.
- Implemented `induce --use-llm` best-effort provider wiring (OpenAI/echo via settings) with graceful fallback to heuristic induction.
- Added sample benchmark query dataset and convenience script `scripts/review_skills.py`.

## 0.1.0

- Initial library scaffold and packaging (`src/` layout, CLI, scripts, examples).
- **Behavior adaptation:** trace loading/normalization, heuristic (optional LLM-refined) skill induction, human/auto review with diffing, versioned Skill Box promotion/storage, and evaluation helpers.
- **Knowledge adaptation:** code extraction to knowledge graph (files/symbols/imports/calls/defines), dedup/canonicalization, anchor + personalized PageRank retrieval, regex/text baselines, benchmarking and incremental update cost measurement.
- **Model adaptation:** inference interfaces (echo/template + lazy HF/PEFT runner), rule-based base-vs-adapter router/dispatch, and training/quantization analysis utilities.
- **Integration:** CLI/scripts, sample data, unit/end-to-end tests, and reproducible validation workflow.
