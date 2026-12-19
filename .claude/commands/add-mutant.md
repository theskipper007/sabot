---
description: Add a new mutant to the catalogue, with tests and docs
argument-hint: <surface> <one-line description of the defect>
---
Add a mutant for: $ARGUMENTS

1. Read `AGENTS.md`, `sabot/config.py` and `sabot/mutation/mutants.py`.
2. If the systems need a new config flag for this defect, add it to `config.py` with a default that keeps the baseline unchanged, and make the system read it.
3. Append the `Mutant` to `CATALOGUE` with id, surface, name, `why` (the real defect) and `targets`. Use `_edit` or `_set` so a missing target raises.
4. Update `test_catalogue_has_the_16_documented_mutants`, and add a test that the mutant changes exactly what it claims.
5. Add a row to the README's mutant catalogue.
6. Run `/dry-run`. Do not start a real run.
