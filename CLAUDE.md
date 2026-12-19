# CLAUDE.md

Read `AGENTS.md` first: it is the working contract for this repo (map, commands, invariants).

Claude Code specifics:

- Project slash commands live in `.claude/commands/`: `/dry-run`, `/add-mutant`, `/review-run`.
- Before you finish a task, run `python -m pytest -q` and `python -m pyflakes sabot tests`.
- Ask before any command that calls a paid API (`python -m sabot run` without `--dry-run`).
