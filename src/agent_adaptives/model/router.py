"""Query routing between base and adapted models."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


Predicate = Callable[[str], bool]


@dataclass(slots=True)
class RouteDecision:
    """Result of routing a query to a model target."""

    target: str
    reason: str
    matched_rule: str | None = None
    score: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RouteRule:
    """Simple routing rule based on keywords/regex/predicate."""

    name: str
    target: str
    keywords: tuple[str, ...] = ()
    pattern: str | None = None
    predicate: Predicate | None = None
    priority: int = 0
    reason: str | None = None

    def matches(self, query: str) -> bool:
        q = query.lower()
        if self.keywords and any(k.lower() in q for k in self.keywords):
            return True
        if self.pattern and re.search(self.pattern, query, flags=re.IGNORECASE):
            return True
        if self.predicate and self.predicate(query):
            return True
        return False


class ModelRouter:
    """Route queries to base or adapted model backends via ordered rules."""

    def __init__(
        self,
        rules: Iterable[RouteRule] | None = None,
        *,
        default_target: str = "base",
        adapter_target: str = "adapter",
        base_target: str = "base",
    ) -> None:
        self.base_target = base_target
        self.adapter_target = adapter_target
        self.default_target = default_target
        self.rules: list[RouteRule] = list(rules) if rules is not None else self.default_rules()

    @classmethod
    def default_rules(cls, adapter_target: str = "adapter") -> list[RouteRule]:
        """Default heuristics (e.g. route polite/tone-sensitive prompts to adapter)."""
        return [
            RouteRule(
                name="polite-tone",
                target=adapter_target,
                keywords=(
                    "polite",
                    "politely",
                    "courteous",
                    "kindly",
                    "please rewrite",
                    "friendly tone",
                    "super polite",
                    "more polite",
                ),
                pattern=r"\b(thank you|would you mind|could you please)\b",
                priority=100,
                reason="Query requests polite/courteous tone suited to fine-tuned adapter",
            ),
            RouteRule(
                name="tone-style",
                target=adapter_target,
                keywords=("tone", "rephrase", "rewrite", "warm", "empathetic"),
                pattern=r"\b(make it|rewrite).{0,30}\b(nicer|polite|friendly)\b",
                priority=50,
                reason="Query requests tone/style adaptation",
            ),
        ]

    def add_rule(self, rule: RouteRule) -> None:
        self.rules.append(rule)

    def route(self, query: str) -> RouteDecision:
        """Return routing decision for a query."""
        matches = [r for r in self.rules if r.matches(query)]
        if not matches:
            return RouteDecision(
                target=self.default_target,
                reason=f"No routing rule matched; using default target '{self.default_target}'",
                matched_rule=None,
                score=0.0,
            )
        # Highest priority first; stable tie-breaker by name
        matches.sort(key=lambda r: (r.priority, r.name), reverse=True)
        chosen = matches[0]
        return RouteDecision(
            target=chosen.target,
            reason=chosen.reason or f"Matched rule '{chosen.name}'",
            matched_rule=chosen.name,
            score=1.0,
            metadata={"matched_rules": [m.name for m in matches]},
        )

    def route_target(self, query: str) -> str:
        return self.route(query).target

    def dispatch(
        self,
        query: str,
        runners: dict[str, Any],
        **generate_kwargs: Any,
    ) -> tuple[RouteDecision, Any]:
        """Route and generate using a mapping of target -> runner/generator."""
        decision = self.route(query)
        runner = runners.get(decision.target) or runners.get(self.default_target)
        if runner is None:
            raise KeyError(f"No runner configured for target '{decision.target}' or default '{self.default_target}'")
        if hasattr(runner, "generate"):
            result = runner.generate(query, **generate_kwargs)
        elif callable(runner):
            result = runner(query, **generate_kwargs)
        else:
            raise TypeError(f"Runner for target '{decision.target}' must be callable or have .generate()")
        return decision, result
