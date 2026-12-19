---
description: Run the offline end-to-end check and summarise it
---
Run `python -m pytest -q`, then `python -m sabot run --dry-run --n-rag 6 --n-agent 4 -k 2 --out /tmp/sabot.dry.json`.
Report: test result, number of mutants run / N/A, and the estimated cost of the same run on Anthropic.
Remind the reader that dry-run scores are meaningless. Do not start a real run.
