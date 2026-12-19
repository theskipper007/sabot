"""Claude through the official Messages API SDK (optional dependency)."""
from __future__ import annotations

import os
import random
import time

from ..types import Response, ToolCall


class AnthropicBackend:
    name = "anthropic"

    def __init__(self):
        import anthropic  # optional dependency
        # Pin the endpoint: an inherited ANTHROPIC_BASE_URL (e.g. from a dev tool's own
        # environment) must not silently redirect the run. Override explicitly if needed.
        self._client = anthropic.Anthropic(
            base_url=os.environ.get("SABOT_ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def call(self, req: dict) -> Response:  # pragma: no cover - needs credentials
        msgs: list[dict] = []
        for m in req["messages"]:
            if m["role"] == "assistant":
                content = []
                if m.get("content"):
                    content.append({"type": "text", "text": m["content"]})
                for t in m.get("tool_calls") or []:
                    content.append({"type": "tool_use", "id": t["id"], "name": t["name"], "input": t["args"]})
                msgs.append({"role": "assistant", "content": content})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
            else:
                msgs.append({"role": "user", "content": m["content"]})
        # No sampling parameters: Claude Haiku 5.5 accepts only the API defaults, and API
        # version 2026-10-21 rejects `temperature` on every model. Both tiers therefore
        # sample at the API default; the temperature mutant is N/A on this backend.
        kw = dict(model=req["model"], max_tokens=req["max_tokens"], system=req["system"],
                  messages=msgs)
        if req["model"].startswith("claude-haiku-5"):
            # thinking would spend max_tokens on hidden reasoning; keep the request plain
            kw["thinking"] = {"type": "disabled"}
        if req["tools"]:
            kw["tools"] = [{"name": t["name"], "description": t["description"],
                            "input_schema": t["parameters"]} for t in req["tools"]]
        import anthropic
        for attempt in range(6):
            try:
                r = self._client.messages.create(**kw)
                break
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
                if attempt == 5:
                    raise
                # exponential backoff with jitter, so parallel workers do not retry in lockstep
                    time.sleep(2 ** attempt + random.random())
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, args=dict(b.input)) for b in r.content if b.type == "tool_use"]
        stop = {"max_tokens": "length", "tool_use": "tool_use", "refusal": "refusal"}.get(r.stop_reason, "stop")
        return Response(text=text, tool_calls=calls, stop_reason=stop,
                        input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens, model=r.model)


    def model_info(self, model: str) -> dict:
        return {"name": model}

    def version(self) -> str:
        import anthropic
        return f"anthropic-python {anthropic.__version__}"


def env_has_anthropic() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
