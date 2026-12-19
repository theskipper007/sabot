"""The one interface the systems call: LLM.chat(), with an on-disk response cache,
a spend cap and usage accounting in front of a pluggable backend.

Neutral message format used by the systems:
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}

Backends (see .backends): anthropic (Claude Messages API), ollama (local), fake (--dry-run).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from .backends import make_backend
from .types import BudgetExceeded, Response, ToolCall, Usage

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "llm"


class LLM:
    """Wraps a backend with caching and usage accounting. Thread-safe.

    The spend cap is checked before each uncached call, but spend is only added when a
    call returns. With N parallel workers up to N calls can be in flight when the cap is
    crossed, so the cap is soft: the published run spent $0.463 against a $0.45 cap.
    """

    def __init__(self, backend: str, cache: bool = True, host: str = "http://localhost:11434",
                 max_usd: float | None = None):
        self.backend = backend
        self.max_usd = max_usd
        self.cache = cache and backend != "fake"
        self.usage = Usage()
        self._lock = threading.Lock()
        self._impl = make_backend(backend, host)

    def chat(self, *, model: str, system: str, messages: list[dict], tools: list[dict] | None,
             temperature: float, max_tokens: int, seed: int, tag: str) -> Response:
        # The request dict is the cache key: changing its fields or their values
        # invalidates every cached response, including the published run's.
        req = {"backend": self.backend, "model": model, "system": system, "messages": messages,
               "tools": tools or [], "temperature": temperature, "max_tokens": max_tokens,
               "seed": seed, "tag": tag}
        key = hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if self.cache and path.exists():
            r = _read_cached(path)
        else:
            if self.max_usd is not None and self.usage.usd >= self.max_usd:
                raise BudgetExceeded(f"spend ${self.usage.usd:.4f} reached the ${self.max_usd} cap; aborting")
            r = self._impl.call(req)
            if self.cache:
                _write_cached(path, r)
        with self._lock:
            self.usage.add(r, self.backend, model)
        return r

    def model_info(self, model: str) -> dict:
        return self._impl.model_info(model)

    def server_version(self) -> str:
        return self._impl.version()


def _read_cached(path: Path) -> Response:
    d = json.loads(path.read_text(encoding="utf-8"))
    return Response(text=d["text"], tool_calls=[ToolCall(**t) for t in d["tool_calls"]],
                    stop_reason=d["stop_reason"], input_tokens=d["input_tokens"],
                    output_tokens=d["output_tokens"], model=d["model"], cached=True)


def _write_cached(path: Path, r: Response) -> None:
    """Write to a temp file, then rename: a crash mid-write never leaves a truncated entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({
        "text": r.text, "tool_calls": [t.__dict__ for t in r.tool_calls],
        "stop_reason": r.stop_reason, "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens, "model": r.model}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
