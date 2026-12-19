"""Deterministic offline stub used by --dry-run. It exercises the plumbing only;
its scores mean nothing and are never reported as results."""
from __future__ import annotations

import json
import re

from ..types import Response, ToolCall


class FakeBackend:
    name = "fake"

    def call(self, req: dict) -> Response:
        """Offline stub. Answers with the first capitalised phrase of the first passage
        (RAG) or does search -> read -> finish (agent). Exists only to exercise the
        plumbing; its 'scores' mean nothing."""
        msgs = req["messages"]
        n_in = sum(len(str(m.get("content", ""))) for m in msgs) // 4 + len(req["system"]) // 4
        if not req["tools"]:
            ctx = msgs[-1]["content"]
            m = re.search(r"\[1\][^\n]*\n([^\n]+)", ctx)
            words = (m.group(1) if m else "unknown").split()[:3]
            return Response(text=json.dumps({"answer": " ".join(words), "passages": [1]}),
                            input_tokens=n_in, output_tokens=12, model="fake")
        names = {t["name"] for t in req["tools"]}
        n_tool = sum(1 for m in msgs if m["role"] == "tool")
        question = msgs[0]["content"]
        if n_tool == 0 and "search" in names:
            return Response(text="", tool_calls=[ToolCall("c0", "search", {"query": question})],
                            stop_reason="tool_use", input_tokens=n_in, output_tokens=10, model="fake")
        if n_tool == 1 and "read" in names:
            last = msgs[-1]["content"]
            m = re.search(r"^- (.+?):", last, re.M)
            title = m.group(1) if m else question.split()[0]
            return Response(text="", tool_calls=[ToolCall("c1", "read", {"title": title})],
                            stop_reason="tool_use", input_tokens=n_in, output_tokens=10, model="fake")
        last = msgs[-1]["content"] if msgs[-1]["role"] == "tool" else ""
        ans = " ".join(last.split()[:2]) or "unknown"
        return Response(text="", tool_calls=[ToolCall("c2", "finish", {"answer": ans})],
                        stop_reason="tool_use", input_tokens=n_in, output_tokens=10, model="fake")


    def model_info(self, model: str) -> dict:
        return {"name": model}

    def version(self) -> str:
        return "fake"
