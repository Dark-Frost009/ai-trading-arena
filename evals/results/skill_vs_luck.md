# Skill vs luck

Each agent's return compared with the 20 random-trader runs on the same days. 19 or 20 of 20 is the rough line for 'better than luck'. One coin, fake money, not financial advice.

## Full 2025 season

Random runs: worst -20.65%, median -7.52%, best +17.79%.

| Agent | Return | Random runs beaten | Verdict | Beats cash (0%)? |
|---|---|---|---|---|
| rule_momentum | -12.53% | 7 of 20 | inside the range luck gives | no |
| rule_cautious | -7.71% | 10 of 20 | inside the range luck gives | no |
| llm_momentum | -12.86% | 7 of 20 | inside the range luck gives | no |
| llm_cautious | -1.53% | 15 of 20 | inside the range luck gives | no |

## Q1 2025

Random runs: worst -19.96%, median -9.02%, best +0.71%.

| Agent | Return | Random runs beaten | Verdict | Beats cash (0%)? |
|---|---|---|---|---|
| rule_momentum | -14.38% | 1 of 20 | inside the range luck gives | no |
| rule_cautious | -4.08% | 18 of 20 | inside the range luck gives | no |
| llm_cautious (temp 0) | -0.30% | 19 of 20 | better than luck usually gives | no |
| llm_momentum (temp 0, old prompt) | -7.30% | 12 of 20 | inside the range luck gives | no |
| llm_cautious run 1 | -0.31% | 19 of 20 | better than luck usually gives | no |
| llm_cautious run 2 | -0.19% | 19 of 20 | better than luck usually gives | no |

## Q4 2023 (rising)

Random runs: worst +2.71%, median +20.31%, best +35.07%.

| Agent | Return | Random runs beaten | Verdict | Beats cash (0%)? |
|---|---|---|---|---|
| rule_momentum | +20.20% | 10 of 20 | inside the range luck gives | yes |
| rule_cautious | +12.34% | 3 of 20 | inside the range luck gives | yes |
| llm_cautious (temp 0) | -1.29% | 0 of 20 | worse than every random run | no |
| llm_momentum (temp 0, old prompt) | +21.90% | 12 of 20 | inside the range luck gives | yes |
| llm_cautious run 1 | +3.63% | 1 of 20 | inside the range luck gives | yes |
| llm_cautious run 2 | +1.52% | 0 of 20 | worse than every random run | yes |
