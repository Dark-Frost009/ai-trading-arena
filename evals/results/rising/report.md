# Multi-run report: Q4 2023

Q4 2023 only (92 days, a rising quarter), one coin (BTC), fake money. Past results say nothing about future prices. Not financial advice.

## The same days, played once (plain code, or the LLM agents at temperature 0)

| Strategy | Return | Max drawdown | Trades |
|---|---|---|---|
| buy-and-hold | +50.75% | 6.61% | 2 |
| all-cash | +0.00% | 0.00% | 0 |
| rule_momentum | +20.20% | 8.02% | 10 |
| rule_cautious | +12.34% | 3.56% | 6 |
| llm_momentum (temp 0) | +21.90% | 6.37% | 64 |
| llm_cautious (temp 0) | +8.82% | 1.05% | 9 |
| random (mean of 20) | +20.65% | 4.44% | 9.5 |

Random trader over 20 seeds: worst +2.71%, best +35.07%, average +20.65%. This is the range that luck alone gives.

## LLM agents over the repeat runs (temperature 0.7, seed = run number)

| Agent | Temp 0 | Runs | Worst | Best | Average | Spread (std) | Beat buy-and-hold |
|---|---|---|---|---|---|---|---|
| llm_cautious | +8.82% | 2 | +10.13% | +10.60% | +10.37% | 0.33 pts | 0 of 2 |
| llm_momentum | +21.90% | 2 | +19.88% | +22.85% | +21.37% | 2.10 pts | 0 of 2 |

- llm_cautious beat buy-and-hold (+50.75%) in 0 of 2 runs, and beat simply holding cash (+0.00%) in 2 of 2.
- llm_momentum beat buy-and-hold (+50.75%) in 0 of 2 runs, and beat simply holding cash (+0.00%) in 2 of 2.

## Model time, cost and cut-off answers per run

| Run | Model | Answers | Model time | Seconds per answer | Cost | Cut off (momentum / cautious) |
|---|---|---|---|---|---|---|
| 1 | ollama:qwen3:4b-instruct@temperature=0.7,seed=1 | 184 | 215 min | 70.1 | $0.00 | 0 / 20 |
| 2 | ollama:qwen3:4b-instruct@temperature=0.7,seed=2 | 184 | 200 min | 65.1 | $0.00 | 0 / 15 |
