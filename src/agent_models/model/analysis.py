"""Training, loss, and quantization analysis helpers (data-driven)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                rows.append({"value": obj})
    return rows


def load_training_stats(path: str | Path) -> Any:
    """Load training stats/artifacts from JSON, JSONL, or CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        return _read_jsonl(p)
    if suffix == ".json":
        return _read_json(p)
    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(row) for row in reader]
    # Fallback: try JSON then JSONL
    try:
        return _read_json(p)
    except Exception:
        return _read_jsonl(p)


def extract_loss_curve(stats: Any) -> list[dict[str, Any]]:
    """Normalize loss curve points from common stats formats."""
    points: list[dict[str, Any]] = []
    if isinstance(stats, dict):
        # HF Trainer log_history or similar
        if isinstance(stats.get("log_history"), list):
            stats = stats["log_history"]
        elif isinstance(stats.get("loss_curve"), list):
            stats = stats["loss_curve"]
        elif isinstance(stats.get("history"), list):
            stats = stats["history"]
    if isinstance(stats, list):
        for i, item in enumerate(stats):
            if not isinstance(item, dict):
                continue
            loss = item.get("loss", item.get("train_loss", item.get("eval_loss")))
            if loss is None:
                continue
            step = item.get("step", item.get("global_step", item.get("epoch", i)))
            points.append({"step": step, "loss": float(loss), **{k: v for k, v in item.items() if k not in {"loss", "train_loss", "eval_loss", "step", "global_step"}}})
    return points


def summarize_training_stats(stats: Any) -> dict[str, Any]:
    """Compute a compact summary from training stats/artifacts."""
    data = stats if isinstance(stats, dict) else {}
    curve = extract_loss_curve(stats)
    losses = [p["loss"] for p in curve if "loss" in p]
    summary: dict[str, Any] = {
        "num_points": len(curve),
        "initial_loss": losses[0] if losses else data.get("initial_loss"),
        "final_loss": losses[-1] if losses else data.get("final_loss"),
        "min_loss": min(losses) if losses else data.get("min_loss"),
        "max_loss": max(losses) if losses else data.get("max_loss"),
    }
    # Pass through commonly relevant metadata when present
    for key in (
        "train_runtime",
        "train_runtime_seconds",
        "training_time_seconds",
        "num_train_epochs",
        "train_samples",
        "num_train_samples",
        "trainable_params",
        "all_params",
        "trainable_percent",
        "base_model",
        "adapter_model",
        "quantization",
    ):
        if isinstance(data, dict) and key in data:
            summary[key] = data[key]
    if "trainable_params" in summary and "all_params" in summary and summary.get("all_params"):
        try:
            summary.setdefault(
                "trainable_ratio",
                float(summary["trainable_params"]) / float(summary["all_params"]),
            )
        except Exception:
            pass
    return summary


def compare_model_sizes(base: dict[str, Any] | int | float, adapter: dict[str, Any] | int | float) -> dict[str, Any]:
    """Compare base vs adapter/quantized footprint from metadata or byte counts."""

    def _size_bytes(x: Any) -> float | None:
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):
            for k in ("size_bytes", "bytes", "disk_size_bytes", "model_size_bytes"):
                if k in x and x[k] is not None:
                    try:
                        return float(x[k])
                    except Exception:
                        pass
        return None

    base_bytes = _size_bytes(base)
    adapter_bytes = _size_bytes(adapter)
    result: dict[str, Any] = {"base": base, "adapter": adapter}
    if base_bytes is not None:
        result["base_bytes"] = base_bytes
    if adapter_bytes is not None:
        result["adapter_bytes"] = adapter_bytes
    if base_bytes and adapter_bytes:
        result["adapter_to_base_ratio"] = adapter_bytes / base_bytes
        result["reduction_factor"] = base_bytes / adapter_bytes if adapter_bytes else None
        result["savings_bytes"] = base_bytes - adapter_bytes
    return result


def quantization_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract a normalized quantization summary from model/adapter metadata."""
    bits = metadata.get("bits") or metadata.get("quantization_bits") or metadata.get("load_in_bits")
    method = metadata.get("method") or metadata.get("quant_method") or metadata.get("quantization")
    if bits is None and isinstance(method, str):
        for b in ("2", "3", "4", "8", "16", "32"):
            if b in method:
                bits = int(b)
                break
    out = {
        "quantized": bool(metadata.get("quantized", bits is not None)),
        "bits": bits,
        "method": method,
    }
    for k in ("dtype", "compute_dtype", "double_quant", "group_size", "memory_footprint_bytes"):
        if k in metadata:
            out[k] = metadata[k]
    return out
