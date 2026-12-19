---
description: Explain a results.json in plain words
argument-hint: [path to results.json]
---
Read ${ARGUMENTS:-results.json}. Report:
- the baseline noise floor per sub-suite (mean, sigma_run, MDE_run, MDE_sample)
- each mutant's verdict, split into killed, escaped below MDE, and escaped with no drop
- the witness for every escape (what the mutant actually did)
- spend and cache hits
Flag anything that looks inconsistent (for example a kill with delta below critical). Do not edit results files.
