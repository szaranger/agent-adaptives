"""Example: route queries and compare base vs adapted (simulated) responses."""

from __future__ import annotations

import json
from pathlib import Path

from agent_adaptives.model import (
    ModelRouter,
    TemplateModelRunner,
    compare_base_and_adapter,
    load_training_stats,
    quantization_summary,
    summarize_training_stats,
)


def main() -> None:
    # Simulated base and "super polite" adapter runners (no HF deps required).
    base = TemplateModelRunner(model_name="qwen-base", transform=lambda s: f"Answer: {s}")
    polite_adapter = TemplateModelRunner(
        model_name="qwen-base",
        adapter_name="super-polite-lora",
        transform=lambda s: f"Answer: Of course! I'd be happy to help. {s} Thank you for asking.",
    )

    router = ModelRouter()
    queries = [
        "Could you please rewrite this email in a polite tone?",
        "Explain how PageRank works in graph retrieval.",
    ]

    for q in queries:
        decision = router.route(q)
        print("\nQuery:", q)
        print("Route:", decision.target, "-", decision.reason)
        out = compare_base_and_adapter(q, base_runner=base, adapter_runner=polite_adapter)
        print("Base   :", out["base"].text)
        print("Adapter:", out["adapter"].text)

    # Optional: inspect training/quantization artifacts if provided
    stats_path = Path("data/model/training_stats.json")
    if stats_path.exists():
        stats = load_training_stats(stats_path)
        print("\nTraining summary:", json.dumps(summarize_training_stats(stats), indent=2))
    qmeta_path = Path("data/model/quantization.json")
    if qmeta_path.exists():
        qmeta = load_training_stats(qmeta_path)
        if isinstance(qmeta, dict):
            print("Quantization:", json.dumps(quantization_summary(qmeta), indent=2))
    else:
        print("\n(Provide data/model/*.json artifacts to display training/quantization summaries.)")


if __name__ == "__main__":
    main()
