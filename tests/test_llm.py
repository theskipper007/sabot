"""The LLM layer: backends plug in behind one client, and the response cache is safe to interrupt."""
import json

from sabot.llm import LLM, Response, ToolCall
from sabot.llm import client as client_mod
from sabot.llm.backends import make_backend
from sabot.mutation import BY_ID
from sabot.config import baseline


def test_cache_write_is_atomic(tmp_path):
    path = tmp_path / "ab" / "abcdef.json"
    client_mod._write_cached(path, Response(text="hi", tool_calls=[ToolCall("c0", "finish", {"answer": "x"})],
                                            input_tokens=3, output_tokens=1, model="m"))
    assert json.loads(path.read_text())["text"] == "hi"
    assert not list(path.parent.glob("*.tmp")), "temp file must be renamed away"
    r = client_mod._read_cached(path)
    assert r.cached and r.tool_calls[0].args == {"answer": "x"}


def test_cache_key_is_stable(tmp_path, monkeypatch):
    """Same request, same cache entry: a rerun replays instead of calling the backend again."""
    monkeypatch.setattr(client_mod, "CACHE_DIR", tmp_path)
    llm = LLM("fake")
    llm.cache = True  # the fake backend is uncached by default; force it here
    kw = dict(model="fake-large", system="s", messages=[{"role": "user", "content": "Context:\n[1] A: b\nQ"}],
              tools=None, temperature=0.0, max_tokens=64, seed=1, tag="t")
    first, second = llm.chat(**kw), llm.chat(**kw)
    assert not first.cached and second.cached and first.text == second.text
    assert llm.usage.cache_hits == 1


def test_backends_share_one_interface():
    fake = make_backend("fake")
    assert fake.name == "fake" and fake.version() == "fake" and fake.model_info("x") == {"name": "x"}


def test_m3_cuts_both_token_budgets_by_40_percent():
    base = baseline("fake")
    out = BY_ID["M3"].apply(base, "fake")
    assert out.model.max_tokens == int(base.model.max_tokens * 0.6)
    assert out.agent.max_tokens == int(base.agent.max_tokens * 0.6)
