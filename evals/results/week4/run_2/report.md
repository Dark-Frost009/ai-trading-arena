# Week 4: News and Chart agents, Q4 2023 (92 days), repeat run 2 (temperature 0.7, seed 2)

Fake money, one coin (BTC), a rising quarter. Past results say nothing about future prices. Not financial advice.

| Strategy | Return | Max drawdown | Sharpe | Trades | Fees |
|---|---|---|---|---|---|
| buy-and-hold | +50.75% | 6.61% | 3.99 | 2.0 | $25.09 |
| all-cash | +0.00% | 0.00% | 0.0 | 0.0 | $0.0 |
| rule_momentum | +20.20% | 8.02% | 2.57 | 10.0 | $89.99 |
| rule_cautious | +12.34% | 3.56% | 2.45 | 6.0 | $33.77 |
| random (mean of 20) | +20.65% | 4.44% | 3.38 | 9.5 | $35.39 |
| llm_news | +21.05% | 4.98% | 3.42 | 49.0 | $136.55 |
| llm_chart | +25.57% | 5.15% | 3.65 | 71.0 | $119.78 |

Random trader over 20 seeds: worst +2.71%, best +35.07%.

| Agent | Beat buy-and-hold | Beat cash | Random runs beaten | Answers ok / retried / error | Model time | Seconds per answer |
|---|---|---|---|---|---|---|
| llm_news (qwen3:4b-instruct@temperature=0.7,seed=2) | no | yes | 10/20 | 92 / 0 / 0 | 98 min | 64 s |
| llm_chart (qwen3-vl:4b-instruct@temperature=0.7,seed=2) | no | yes | 14/20 | 92 / 0 / 0 | 142 min | 93 s |

Headlines quarantined by the injection filter during the season: 0 (listed in quarantined.csv; these are real headlines, so each one is a false alarm unless it really was an injection attempt).
