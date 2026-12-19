"""Shared types for the LLM layer: the neutral response format, usage accounting, prices."""
from __future__ import annotations

from dataclasses import dataclass, field

# USD per 1M tokens (input, output). Ollama is local: $0.
# Anthropic prices as published 2026-11 (claude-api skill table, cached 2026-11-03).
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
}

# --dry-run cost estimate: fake models stand in for these, and the fake backend counts
# chars/4, so scale by 1.3 (Haiku 5.5's tokenizer counts ~30% more) to stay pessimistic.
DRY_RUN_PRICE_AS = {"fake-large": "claude-haiku-5-5", "fake-small": "claude-haiku-4-5"}
DRY_RUN_TOKEN_FUDGE = 1.3


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Response:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "stop"  # "stop" | "length" | "tool_use" | "refusal"
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    cached: bool = False


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    est_usd: float = 0.0  # dry-run only: what the same calls would cost on Anthropic
    by_model: dict = field(default_factory=dict)

    def add(self, r: Response, backend: str, model: str):
        self.calls += 1
        if r.cached:
            self.cache_hits += 1
            return  # a cache hit costs nothing on this run
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        bm = self.by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        bm["calls"] += 1
        bm["input_tokens"] += r.input_tokens
        bm["output_tokens"] += r.output_tokens
        if backend == "anthropic":
            pin, pout = PRICES.get(model, (0.0, 0.0))
            c = r.input_tokens / 1e6 * pin + r.output_tokens / 1e6 * pout
            self.usd += c
            bm["usd"] += c
        elif backend == "fake":
            pin, pout = PRICES[DRY_RUN_PRICE_AS.get(model, "claude-haiku-5-5")]
            self.est_usd += DRY_RUN_TOKEN_FUDGE * (r.input_tokens / 1e6 * pin + r.output_tokens / 1e6 * pout)

