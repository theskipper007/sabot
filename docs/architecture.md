# Architecture

sabot is one linear pipeline in `sabot/runner.py:run()`. Every stage is deterministic code; the
only model calls are the systems under test answering questions.

## The run

1. **Data** (`sabot/data.py`). Load the first `n_rag + n_agent` HotpotQA validation rows. Build
   one shared corpus from every context paragraph (about 10 per question), mark about 30% of
   non-gold paragraphs as restricted (a hash of the title), and record the file's SHA-256.
2. **Baseline** (`sabot/config.py:baseline`). One `SystemConfig` holds every prompt, retrieval
   knob, model setting and tool wiring.
3. **Noise floor** (`sabot/evaluation/stats.py:noise_floor`). Run the whole suite `k` times on
   the unmutated config (tags `base0..base{k-1}`). Compute per sub-suite: run-to-run sigma, SE,
   MDE_run (floored at 1/n), MDE_sample, the per-case majority vote and stable-pass cases.
4. **Mutants** (`sabot/mutation/mutants.py`). For each catalogue entry, `apply()` returns a
   deep-copied, changed config, or raises `MutantNotApplied` (wrong backend, missing edit
   target, or an unchanged config).
5. **Mutant run.** Rerun only the sub-suites the mutant targets, `r` times (tags `mut:<id>:<j>`).
6. **Verdict** (`stats.is_killed`). Killed iff delta > t(1 − alpha/m, k − 1) · SE and delta > 0,
   where m is the number of sub-suites the mutant touches (Bonferroni). McNemar counts and a
   `witness` (what the mutant actually did, independent of the suite) are recorded alongside.
7. **Report** (`sabot/report.py`). `results.json` with full provenance (git commit, model IDs,
   dataset hash, seeds, stats formulas, spend) and `report.txt`.

## Modules

```
cli.py ──► runner.py ──► systems/{rag,agent}.py ──► llm/client.py ──► llm/backends/*
                │              ▲                         │
                │         config.py (SystemConfig)    .cache/llm (SHA-256 keyed responses)
                ├──► mutation/mutants.py (SystemConfig -> SystemConfig)
                ├──► evaluation/evals.py (pass/fail per case)
                ├──► evaluation/stats.py (noise floor, kill rule)
                └──► report.py (results.json, report.txt)
```

## Design decisions

| Decision | Why | Cost |
|---|---|---|
| Mutants are config edits, not AST mutations | LLM systems regress through prompts, retrieval, models and tool wiring; config edits are exact and checkable | the systems must expose flags such as `authorize` and `bindings` |
| The system under test is one dataclass | a mutant is a pure function; `apply` can detect equivalent mutants with `==` | every knob must be routed through config |
| Run-to-run noise floor with a t-test | the baseline score moves between identical reruns; without it noise would kill mutants | `k` baseline reruns cost money |
| Deterministic scoring, no LLM judge | a judge adds its own variance and drift | the suite sees only what F1 can see |
| Response cache keyed by the full request plus a replicate tag | reruns replay for $0; replicates stay independent calls | any change to the request dict invalidates the cache |
| Backends behind one `call(req)` interface | the systems never know which provider runs | the neutral message format must be translated per provider |
| Own BM25 with deterministic ties | library tie-breaking would add noise unrelated to mutants | about 45 lines to maintain |

See `docs/tools.md` for every tool and interface, and `docs/plan.md` for what comes next.
