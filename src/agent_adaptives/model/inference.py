"""Base/adaptor model inference utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True)
class GenerationResult:
    """Normalized text generation result."""

    text: str
    model: str | None = None
    adapter: str | None = None
    backend: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TextGenerator(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult: ...


class EchoModelRunner:
    """Deterministic local runner for demos/tests (no ML dependencies)."""

    def __init__(self, model_name: str = "echo", adapter_name: str | None = None, prefix: str = "") -> None:
        self.model_name = model_name
        self.adapter_name = adapter_name
        self.prefix = prefix

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        _ = kwargs
        text = f"{self.prefix}{prompt}" if self.prefix else prompt
        return GenerationResult(
            text=text,
            model=self.model_name,
            adapter=self.adapter_name,
            backend="echo",
        )


class TemplateModelRunner(EchoModelRunner):
    """Simple rule/template runner useful for simulating base-vs-adapter behavior."""

    def __init__(
        self,
        model_name: str,
        adapter_name: str | None = None,
        *,
        transform=None,
        prefix: str = "",
    ) -> None:
        super().__init__(model_name=model_name, adapter_name=adapter_name, prefix=prefix)
        self._transform = transform

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        base = super().generate(prompt, **kwargs).text
        text = self._transform(base) if self._transform else base
        return GenerationResult(
            text=text,
            model=self.model_name,
            adapter=self.adapter_name,
            backend="template",
        )


class HFTextGenerationRunner:
    """Lazy Hugging Face/PEFT text-generation runner.

    Requires optional deps from `agent-adaptives[hf]` for real model loading.
    """

    def __init__(
        self,
        model_name: str,
        adapter_name: str | None = None,
        *,
        device_map: str | Any = "auto",
        torch_dtype: Any = "auto",
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        tokenizer_name: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.adapter_name = adapter_name
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code
        self.tokenizer_name = tokenizer_name or model_name
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except Exception as e:  # pragma: no cover - depends on optional deps
            raise ImportError(
                "HFTextGenerationRunner requires transformers (and related deps). "
                "Install with `pip install agent-adaptives[hf]`."
            ) from e

        model_kwargs: dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.torch_dtype != "auto":
            model_kwargs["torch_dtype"] = self.torch_dtype
        if self.load_in_4bit:
            model_kwargs["load_in_4bit"] = True

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=self.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)

        if self.adapter_name:
            try:
                from peft import PeftModel  # type: ignore
            except Exception as e:  # pragma: no cover
                raise ImportError("Adapter loading requires peft. Install with `pip install agent-adaptives[hf]`.") from e
            model = PeftModel.from_pretrained(model, self.adapter_name)

        self._tokenizer = tokenizer
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        max_new_tokens = int(kwargs.get("max_new_tokens", 128))
        temperature = kwargs.get("temperature")
        do_sample = bool(kwargs.get("do_sample", temperature is not None))

        inputs = self._tokenizer(prompt, return_tensors="pt")
        if hasattr(self._model, "device"):
            try:
                inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            except Exception:
                pass

        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        if temperature is not None:
            gen_kwargs["temperature"] = float(temperature)
        for k in ("top_p", "top_k", "repetition_penalty"):
            if k in kwargs and kwargs[k] is not None:
                gen_kwargs[k] = kwargs[k]

        outputs = self._model.generate(**inputs, **gen_kwargs)
        text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Best-effort strip echoed prompt
        if text.startswith(prompt):
            text = text[len(prompt):].lstrip()
        return GenerationResult(
            text=text,
            model=self.model_name,
            adapter=self.adapter_name,
            backend="hf",
            metadata={"max_new_tokens": max_new_tokens, "do_sample": do_sample},
        )


def generate(
    prompt: str,
    *,
    model: str | None = None,
    adapter: str | None = None,
    runner: TextGenerator | None = None,
    **kwargs: Any,
) -> GenerationResult:
    """Generate text via provided runner or a local echo fallback.

    This helper keeps a lightweight default path; pass an `HFTextGenerationRunner`
    (or custom runner) for real model inference.
    """
    if runner is not None:
        result = runner.generate(prompt, **kwargs)
        if model and result.model is None:
            result.model = model
        if adapter and result.adapter is None:
            result.adapter = adapter
        return result
    return EchoModelRunner(model_name=model or "echo", adapter_name=adapter).generate(prompt, **kwargs)


def compare_base_and_adapter(
    prompt: str,
    *,
    base_runner: TextGenerator,
    adapter_runner: TextGenerator,
) -> dict[str, GenerationResult]:
    """Run the same prompt against base and adapted runners."""
    return {"base": base_runner.generate(prompt), "adapter": adapter_runner.generate(prompt)}
