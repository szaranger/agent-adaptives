import json
import tempfile
import unittest
from pathlib import Path

from agent_adaptives.model import (
    EchoModelRunner,
    ModelRouter,
    RouteRule,
    TemplateModelRunner,
    compare_base_and_adapter,
    compare_model_sizes,
    extract_loss_curve,
    generate,
    load_training_stats,
    quantization_summary,
    summarize_training_stats,
)


class TestModelScaffold(unittest.TestCase):
    def test_router_default_routes_polite_to_adapter(self) -> None:
        router = ModelRouter()
        decision = router.route("Could you please rewrite this politely?")
        self.assertEqual(decision.target, "adapter")
        self.assertIsNotNone(decision.matched_rule)

    def test_router_default_routes_neutral_to_base(self) -> None:
        router = ModelRouter()
        decision = router.route("Explain how PageRank works")
        self.assertEqual(decision.target, "base")

    def test_router_custom_rule_priority_and_dispatch(self) -> None:
        router = ModelRouter(
            rules=[
                RouteRule(name="low", target="base", keywords=("hello",), priority=1),
                RouteRule(name="high", target="adapter", keywords=("hello",), priority=10),
            ],
            default_target="base",
        )
        d = router.route("hello there")
        self.assertEqual(d.target, "adapter")
        self.assertEqual(d.matched_rule, "high")

        decision, result = router.dispatch(
            "hello", {"base": EchoModelRunner(), "adapter": EchoModelRunner(prefix="[A] ")}
        )
        self.assertEqual(decision.target, "adapter")
        self.assertTrue(result.text.startswith("[A] "))

    def test_generate_and_compare_helpers(self) -> None:
        r = generate("ping", model="m1")
        self.assertEqual(r.text, "ping")
        self.assertEqual(r.backend, "echo")
        base = TemplateModelRunner("base", transform=lambda s: f"base:{s}")
        adapter = TemplateModelRunner("base", "adapter", transform=lambda s: f"adapter:{s}")
        out = compare_base_and_adapter("hi", base_runner=base, adapter_runner=adapter)
        self.assertEqual(out["base"].text, "base:hi")
        self.assertEqual(out["adapter"].text, "adapter:hi")

    def test_analysis_helpers_load_and_summarize(self) -> None:
        stats = {
            "log_history": [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.0}, {"step": 3, "loss": 0.5}],
            "train_runtime_seconds": 3600,
            "trainable_params": 5,
            "all_params": 100,
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stats.json"
            p.write_text(json.dumps(stats), encoding="utf-8")
            loaded = load_training_stats(p)
        curve = extract_loss_curve(loaded)
        self.assertEqual(len(curve), 3)
        self.assertEqual(curve[-1]["loss"], 0.5)
        summary = summarize_training_stats(loaded)
        self.assertEqual(summary["initial_loss"], 2.0)
        self.assertEqual(summary["final_loss"], 0.5)
        self.assertAlmostEqual(summary["trainable_ratio"], 0.05)

        sizes = compare_model_sizes({"size_bytes": 1000}, {"size_bytes": 100})
        self.assertEqual(sizes["reduction_factor"], 10)
        q = quantization_summary({"quantization": "nf4", "bits": 4, "double_quant": True})
        self.assertTrue(q["quantized"])
        self.assertEqual(q["bits"], 4)


if __name__ == "__main__":
    unittest.main()
