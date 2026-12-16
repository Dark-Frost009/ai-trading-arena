# Answer quality before and after the cut-off fix

Written by `python -m evals.answer_quality` from the saved answers (no model calls).

- **cut off**: the first answer hit the token limit (300 before, 512 after).
- **unusable**: the first answer could not be used (cut off, not JSON, field missing or wrong).
- **retried**: unusable, but the one retry was fine (only after the fix).
- **error**: still unusable. No trade happened that day. Before the fix there was
  no retry, and these days were silently counted as holds.
- **trimmed**: usable, but the reason hit the 200-character cap and was cut mid-word.
- **other script**: the reason has non-Latin characters (the model slipped into Chinese).

## Q1 2025

| fix | run | agent | days | cut off | unusable | retried | error | error % | trimmed | other script |
|---|---|---|---|---|---|---|---|---|---|---|
| before | temp 0 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | temp 0 | llm_cautious | 90 | 14 | 14 | 0 | 14 | 15.6 | - | 0 |
| before | run 1 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | run 1 | llm_cautious | 90 | 13 | 13 | 0 | 13 | 14.4 | - | 0 |
| before | run 2 | llm_momentum | 90 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | run 2 | llm_cautious | 90 | 14 | 14 | 0 | 14 | 15.6 | - | 0 |
| after | temp 0 | llm_cautious | 90 | 0 | 0 | 0 | 0 | 0.0 | 46 | 4 |
| after | run 1 | llm_cautious | 90 | 0 | 0 | 0 | 0 | 0.0 | 28 | 0 |
| after | run 2 | llm_cautious | 90 | 0 | 0 | 0 | 0 | 0.0 | 43 | 2 |

## Q4 2023

| fix | run | agent | days | cut off | unusable | retried | error | error % | trimmed | other script |
|---|---|---|---|---|---|---|---|---|---|---|
| before | temp 0 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | temp 0 | llm_cautious | 92 | 21 | 21 | 0 | 21 | 22.8 | - | 0 |
| before | run 1 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | run 1 | llm_cautious | 92 | 20 | 20 | 0 | 20 | 21.7 | - | 0 |
| before | run 2 | llm_momentum | 92 | 0 | 0 | 0 | 0 | 0.0 | - | 0 |
| before | run 2 | llm_cautious | 92 | 15 | 15 | 0 | 15 | 16.3 | - | 0 |
| after | temp 0 | llm_cautious | 92 | 0 | 0 | 0 | 0 | 0.0 | 36 | 2 |
| after | run 1 | llm_cautious | 92 | 0 | 0 | 0 | 0 | 0.0 | 20 | 2 |
| after | run 2 | llm_cautious | 92 | 0 | 0 | 0 | 0 | 0.0 | 40 | 9 |
