"""Local models through Ollama's HTTP API (temperature, seed and num_predict are honoured)."""
from __future__ import annotations

import json
import urllib.request

from ..types import Response, ToolCall


class OllamaBackend:
    name = "ollama"

    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host

    def call(self, req: dict) -> Response:
        msgs = [{"role": "system", "content": req["system"]}]
        for m in req["messages"]:
            if m["role"] == "assistant":
                om = {"role": "assistant", "content": m.get("content", "")}
                if m.get("tool_calls"):
                    om["tool_calls"] = [{"function": {"name": t["name"], "arguments": t["args"]}}
                                        for t in m["tool_calls"]]
                msgs.append(om)
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": req["model"], "messages": msgs, "stream": False,
                "options": {"temperature": req["temperature"], "seed": req["seed"],
                            "num_predict": req["max_tokens"], "num_ctx": 8192}}
        if req["tools"]:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
                for t in req["tools"]]
        data = json.dumps(body).encode()
        hreq = urllib.request.Request(f"{self.host}/api/chat", data=data,
                                      headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(hreq, timeout=600) as f:
            d = json.load(f)
        msg = d.get("message", {})
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(id=f"call_{i}", name=fn.get("name", ""), args=args))
        stop = "length" if d.get("done_reason") == "length" else ("tool_use" if calls else "stop")
        return Response(text=msg.get("content", "") or "", tool_calls=calls, stop_reason=stop,
                        input_tokens=d.get("prompt_eval_count", 0) or 0,
                        output_tokens=d.get("eval_count", 0) or 0, model=d.get("model", req["model"]))


    def model_info(self, model: str) -> dict:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=10) as f:
                tags = json.load(f)
            for m in tags.get("models", []):
                if m["name"] == model or m["model"] == model:
                    return {"name": m["name"], "digest": m["digest"], "details": m.get("details", {})}
        except Exception as e:  # noqa: BLE001
            return {"name": model, "error": str(e)}
        return {"name": model, "error": "not pulled"}

    def version(self) -> str:
        try:
            with urllib.request.urlopen(f"{self.host}/api/version", timeout=10) as f:
                return json.load(f).get("version", "")
        except Exception:  # noqa: BLE001
            return ""
