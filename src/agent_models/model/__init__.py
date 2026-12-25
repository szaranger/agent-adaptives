"""Model adaptation: inference, routing, and analysis utilities."""

from .analysis import (
    compare_model_sizes,
    extract_loss_curve,
    load_training_stats,
    quantization_summary,
    summarize_training_stats,
)
from .inference import (
    EchoModelRunner,
    GenerationResult,
    HFTextGenerationRunner,
    TemplateModelRunner,
    compare_base_and_adapter,
    generate,
)
from .router import ModelRouter, RouteDecision, RouteRule

__all__ = [
    "GenerationResult",
    "EchoModelRunner",
    "TemplateModelRunner",
    "HFTextGenerationRunner",
    "generate",
    "compare_base_and_adapter",
    "RouteDecision",
    "RouteRule",
    "ModelRouter",
    "load_training_stats",
    "extract_loss_curve",
    "summarize_training_stats",
    "compare_model_sizes",
    "quantization_summary",
]
