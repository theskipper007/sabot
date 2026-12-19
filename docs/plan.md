# Plan

v0.1 shipped on 13 Nov 2026: one real run, 15 mutants, 4 killed, 11 escaped, $0.463. The
milestones below take sabot from a research prototype to something a team can put in CI.
Each lists what "done" means, so progress is checkable.

## v0.1.1: housekeeping (this branch)

- [x] Split the LLM layer into a client (cache, spend cap, usage) and one module per backend.
- [x] Group modules into `systems/`, `mutation/`, `evaluation/`, `llm/`.
- [x] Atomic cache writes; jittered retry backoff; M3 as a named function.
- [x] Document the soft spend cap; add `AGENTS.md`, `CLAUDE.md`, CI workflow, slash commands.
- Done when: tests and lint pass, and a dry run gives results identical to v0.1.

## v0.2: a sharper kill rule

- [ ] Make a paired per-case test (McNemar or a per-case bootstrap) the primary kill rule.
- [ ] Support `r >= 2` with Welch's t-test, dropping the equal-variance assumption.
- [ ] Compute the MDE with the same alpha/m as the kill threshold.
- [ ] Correct across mutants (Holm) and report family-wise error.
- [ ] Enforce the spend cap by reserving an estimated cost under the lock before each call.
- Done when: `tests/test_stats.py` covers each rule against hand-computed values, and a real
  rerun documents which verdicts change and why.

## v0.3: harden the suite, measure the drop

- [ ] Add a stronger suite beside the golden-answer one: abstention cases (targets P2), JSON
  validity (P3), citation checks (R3), trace assertions (`authorize_calls > 0`,
  `restricted_leaked == []`, targets A1).
- [ ] Run sabot on both suites with the same mutants.
- Done when: the README reports the escape rate for both suites. That is the loop sabot exists
  for: harden the suite, rerun, show the escape rate fall.

## v0.4: the sabot agent

- [ ] An LLM agent that reads the target repo and proposes mutants through `propose_mutant`
  (see `docs/tools.md`, section 5), validated by the existing `_set` / `_edit` rules.
- [ ] Gate types as deterministic checks; `add_ci_gate` accepts a gate only if it passes every
  baseline run and fails the escaped mutant.
- [ ] A knowledge base of lessons, each linked to its mutant and gate, read on the next run.
- [ ] Freeze accepted mutants into a reviewed catalogue file, so runs stay reproducible.
- Done when: a second run on the same repo blocks every defect class the first run learned.

## v0.5: adopt it anywhere

- [ ] An adapter interface (config in, run one case out) so sabot wraps a team's own system
  instead of shipping toy systems.
- [ ] A GitHub Action that runs the frozen catalogue on a schedule and opens a PR with new
  gates and lessons.
- [ ] Cost controls: shared cached baselines, case sampling per mutant, early stopping.
- Done when: sabot runs against one external RAG system without changes to sabot's code.

## Known issues

- The agent filters restricted search results after BM25 picks its top 5, so it often sees
  fewer than 5 results. A real system pushes the ACL into the query.
- `parse_answer`'s greedy `\{.*\}` regex spans from the first `{` to the last `}`.
- With `r > 1`, per-case stats (McNemar, witness) use only the last mutant run.
- The Ollama backend is implemented but untested in a published run.
