# Multi-run report: Q1 2025

Q1 2025 only (90 days, a falling quarter), one coin (BTC), fake money. Past results say nothing about future prices. Not financial advice.

## The same days, played once (plain code, or the LLM agents at temperature 0)

| Strategy | Return | Max drawdown | Trades |
|---|---|---|---|
| buy-and-hold | -12.90% | 25.95% | 2 |
| all-cash | +0.00% | 0.00% | 0 |
| rule_momentum | -14.38% | 16.68% | 10 |
| rule_cautious | -4.08% | 8.92% | 2 |
| llm_cautious (temp 0) | -0.30% | 0.70% | 8 |
| llm_momentum (temp 0, old prompt) | -7.30% | 13.03% | 85 |
| random (mean of 20) | -8.52% | 14.00% | 10.3 |

Random trader over 20 seeds: worst -19.96%, best +0.71%, average -8.52%. This is the range that luck alone gives.

## LLM agents over the repeat runs (temperature 0.7, seed = run number)

| Agent | Temp 0 | Runs | Worst | Best | Average | Spread (std) | Beat buy-and-hold |
|---|---|---|---|---|---|---|---|
| llm_cautious | -0.30% | 2 | -0.31% | -0.19% | -0.25% | 0.08 pts | 2 of 2 |

- llm_cautious beat buy-and-hold (-12.90%) in 2 of 2 runs, and beat simply holding cash (+0.00%) in 0 of 2.

## Model time, cost and cut-off answers per run

| Run | Model | Answers | Model time | Seconds per answer | Cost | Cut off (momentum / cautious) |
|---|---|---|---|---|---|---|
| 1 | ollama:qwen3:4b-instruct@temperature=0.7,seed=1 | 90 | 80 min | 53.4 | $0.00 | - / 0 |
| 2 | ollama:qwen3:4b-instruct@temperature=0.7,seed=2 | 90 | 100 min | 66.9 | $0.00 | - / 0 |
