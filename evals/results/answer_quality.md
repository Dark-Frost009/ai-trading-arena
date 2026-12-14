# Answer quality before and after the cut-off fix

Written by `python -m evals.answer_quality` from the saved answers (no model calls).

- **cut off**: the first answer hit the token limit (300 before, 512 after).
- **unusable**: the first answer could not be used (cut off, not JSON, field missing or wrong).
- **retried**: unusable, but the one retry was fine (only after the fix).
- **error**: still unusable. No trade happened that day. Before the fix there was
  no retry, and these days were silently counted as holds.

## Q1 2025

| fix | run | agent | days | cut off | unusable | retried | error | error % |
|---|---|---|---|---|---|---|---|---|
| before | temp 0 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 |
| before | temp 0 | llm_cautious | 90 | 14 | 14 | 0 | 14 | 15.6 |
| before | run 1 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 |
| before | run 1 | llm_cautious | 90 | 13 | 13 | 0 | 13 | 14.4 |
| before | run 2 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 |
| before | run 2 | llm_cautious | 90 | 14 | 14 | 0 | 14 | 15.6 |
| after | - | - | not run yet | | | | | |

## Q4 2023

| fix | run | agent | days | cut off | unusable | retried | error | error % |
|---|---|---|---|---|---|---|---|---|
| before | temp 0 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 |
| before | temp 0 | llm_cautious | 92 | 21 | 21 | 0 | 21 | 22.8 |
| before | run 1 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 |
| before | run 1 | llm_cautious | 92 | 20 | 20 | 0 | 20 | 21.7 |
| before | run 2 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 |
| before | run 2 | llm_cautious | 92 | 15 | 15 | 0 | 15 | 16.3 |
| after | - | - | not run yet | | | | | |
