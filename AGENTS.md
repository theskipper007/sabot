# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor and others) working in this repo.
Humans: the README is the overview; this file is the working contract.

## What this repo is

sabot does mutation testing for LLM eval suites. It breaks a working RAG pipeline and a
tool-using agent on purpose, reruns the same eval suite, and counts how many breakages the
suite notices. A noise floor from repeated baseline runs decides what counts as a real drop.

## Map

| Path | What lives there |
|---|---|
| `sabot/config.py` | `SystemConfig`: every prompt, retrieval knob, model setting and tool wiring a mutant may touch |
| `sabot/systems/` | `rag.py`, `agent.py`, `bm25.py`: the two systems under test |
| `sabot/mutation/mutants.py` | the 16-mutant catalogue (`CATALOGUE`, `BY_ID`) |
| `sabot/evaluation/` | `evals.py` (the suite under test), `stats.py` (noise floor, MDE, kill rule, McNemar) |
| `sabot/llm/` | `client.py` (cache, spend cap, usage), `types.py`, `backends/` (anthropic, ollama, fake) |
| `sabot/runner.py`, `sabot/report.py` | orchestration, `results.json`, `report.txt` |
| `docs/` | `architecture.md`, `tools.md`, `plan.md` |

## Commands

```bash
pip install -e ".[anthropic,dev]"
python -m pytest -q                                   # must pass before any commit; no network
python -m sabot run --dry-run --n-rag 6 --n-agent 4 -k 2   # fast end-to-end check, $0
python -m sabot list                                  # print the mutant catalogue
python -m sabot run                                   # real run: costs money, needs ANTHROPIC_API_KEY
```

## Invariants: do not break these

1. **Never start a real run (`python -m sabot run` without `--dry-run`) unless the human asks.** It spends money.
2. **Never read, print, log or commit `.env` or any API key.** The key reaches the code only through `ANTHROPIC_API_KEY`.
3. **Keep the cache key stable.** `LLM.chat` hashes the request dict (`backend, model, system, messages, tools, temperature, max_tokens, seed, tag`). Changing its fields, their values, or the baseline prompts in `config.py` invalidates the published run's cache and its reproducibility. If a change must do this, say so in the commit message.
4. **The baseline is fixed.** Do not tune prompts, retrieval settings or the suite against results. A change to `config.py` baselines needs a fresh real run and a README update.
5. **A mutant applies or raises.** Use `_edit` / `_set`; a target that is missing must raise `MutantNotApplied`, never produce an unchanged config.
6. **`results.json` and `report.txt` are published results.** Never edit them by hand; regenerate them with a real run.
7. **Dry-run numbers are meaningless.** Never quote them as results.

## How to

- **Add a mutant:** append to `CATALOGUE` in `sabot/mutation/mutants.py` with an id, surface, `why` and `targets`. Update `test_catalogue_has_the_16_documented_mutants`, add an assertion that it changes what it claims, and add a README catalogue row.
- **Add a backend:** create `sabot/llm/backends/<name>.py` with a class exposing `call(req) -> Response`, `model_info(model)` and `version()`, register it in `backends/__init__.py:make_backend`, add model tiers to `config.MODEL_TIERS`, and add a test with no network.
- **Change the statistics:** edit `sabot/evaluation/stats.py`, keep the docstring formulas in sync, and add a hand-computed test in `tests/test_stats.py`.

## Style

Python 3.10+, standard library first, dataclasses, type hints on public functions. Comments say why, not what. Keep functions short and pure where the mutation model allows. Run `python -m pyflakes sabot tests` before committing.
