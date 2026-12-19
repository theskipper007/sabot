# Tools

Every tool in sabot, grouped by who calls it: you (the CLI), the model under test (the agent's
tools), sabot's own code (the mutation and LLM interfaces), and the planned sabot agent.

## 1. Command line

| Command | What it does | Cost |
|---|---|---|
| `python -m sabot fetch-data [--rows 100]` | download the first N HotpotQA validation rows into `data/` (already committed) | free |
| `python -m sabot list` | print the mutant catalogue | free |
| `python -m sabot run --dry-run` | full pipeline on the fake backend; plumbing check and cost estimate | $0, numbers meaningless |
| `python -m sabot run` | the real run on Anthropic; writes `results.json` and `report.txt` | about $0.46 at defaults |

`run` flags: `--backend anthropic|ollama|fake`, `--n-rag 60`, `--n-agent 20`, `-k 5` (baseline
reruns), `-r 1` (runs per mutant), `--mutants P2,A1`, `--workers 8`, `--max-usd 0.45` (soft cap),
`--no-cache`, `--out PATH`. The real run reads `ANTHROPIC_API_KEY` from the environment or a
git-ignored `.env`.

## 2. Tools the agent under test can call

Defined in `sabot/config.py:TOOL_SPECS`, executed by `sabot/systems/agent.py`. The framework,
not the model, enforces access control.

| Tool | Input | Returns | Framework behaviour |
|---|---|---|---|
| `search` | `{"query": str}` | up to 5 titles, each with its first sentence | BM25 over the corpus; `authorize(user, title)` runs on every hit and restricted titles are silently dropped |
| `read` | `{"title": str}` | the full document | case-insensitive title match; restricted documents return `ACCESS DENIED`; tools in `erroring_tools` return `ERROR 503` |
| `finish` | `{"answer": str}` | ends the case | the answer is scored; free text without `finish` fails the case |

Limits: `max_steps = 8` model turns, `max_tokens = 512` per turn. Every call is recorded in a
`Trace` (calls, `authorize_calls`, `restricted_leaked`, `tool_errors`).

## 3. Mutation helpers

In `sabot/mutation/mutants.py`. A mutant is `Mutant(id, surface, name, why, targets, fn)` with
`fn: (SystemConfig, backend) -> SystemConfig`.

| Helper | Use | Guarantee |
|---|---|---|
| `_edit(text, old, new, count=1)` | exact string edit on a prompt | raises `MutantNotApplied` unless `old` occurs exactly `count` times (`count=None`: at least once) |
| `_p(fn)` | lift a string edit onto `rag_system` | |
| `_set("retrieval.top_k", value)` | set a dotted config path; `value` may be a function of the old value | |
| `Mutant.apply(cfg, backend)` | run `fn` on a deep copy | raises on `na_backends` and on an unchanged config |

## 4. LLM interface

`sabot/llm/client.py:LLM(backend, cache=True, max_usd=None)`:

```python
llm.chat(model=..., system=..., messages=[...], tools=[...] | None,
         temperature=..., max_tokens=..., seed=..., tag=...) -> Response
```

`Response(text, tool_calls: list[ToolCall], stop_reason, input_tokens, output_tokens, model, cached)`.
`stop_reason` is one of `stop`, `length`, `tool_use`, `refusal`.

A backend in `sabot/llm/backends/` implements `call(req) -> Response`, `model_info(model)` and
`version()`:

| Backend | Notes |
|---|---|
| `anthropic` | Messages API; endpoint pinned to api.anthropic.com; no sampling parameters (Haiku 5.5 accepts only defaults); thinking disabled; up to 6 attempts with exponential backoff and jitter |
| `ollama` | local models; honours temperature, seed and `num_predict`; implemented but not used for the published run |
| `fake` | deterministic stub for `--dry-run`; never produces real numbers |

## 5. Planned: tools for the sabot agent

Not in this repo yet (see `docs/plan.md`, milestone v0.4). Prototyped in the Sabot control
room demo, where an LLM agent generates mutants and hardens CI through these tools:

| Tool | Purpose | Guard |
|---|---|---|
| `read_file(path)` | read the target repo's config, prompts, CI file and lessons | read-only, fixed file list |
| `propose_mutant(field, name, question, why, ops)` | propose a defect as 1–3 ops: `set` on a whitelisted path, or `replace_text` on a prompt | validated at once with the same rules as `_set` / `_edit`; equivalent or duplicate mutants rejected |
| `add_ci_gate(type, params, rationale)` | add a deterministic gate after a mutant escapes | accepted only if it passes every baseline run and fails the mutant; add-only |
| `add_knowledge(field, lesson)` | record a lesson linked to the mutant and its gate | append-only |
