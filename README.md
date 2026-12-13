# AI Trading Arena

An experiment where AI agents trade on historical crypto prices with fake money. Not financial advice, and no real trades are ever placed.

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # on Windows
pip install -r requirements.txt
python -m arena.prices build  # checks the frozen data file, then loads it into data/prices.duckdb
python -m pytest              # runs the tests (no internet needed)
```

## Step 1: one frozen year of daily BTC prices

The season is fixed to **2025-01-01 to 2025-12-31** (365 days of BTC/USDT daily prices). The data was downloaded once from Binance's free public market-data API (`data-api.binance.vision`, no account or key) and saved as `data/btc_daily_2025.csv`, which is kept in git.

Its SHA-256 checksum is stored in `data/btc_daily_2025.csv.sha256`. `python -m arena.prices build` and the tests refuse to run if the file no longer matches that checksum, so the numbers below can't change without anyone noticing. `arena/validate.py` also stops with an error on missing days, repeated days, zero, negative or blank prices, or highs and lows that don't make sense.

The one-time download command was `python -m arena.prices download`. It will not overwrite an existing snapshot.

## Step 2: the replay engine (no lookahead)

`arena/replay.py` plays the price history back one day at a time. On day D it only hands out rows up to and including day D, and only the plain columns date, open, high, low, close and volume.

The main lookahead test is a "truncation test" (`tests/test_replay.py` and `tests/test_season.py`): whatever a strategy is shown on day D, and whatever it decides, must be exactly the same when every day after D is deleted from the data. If any future information leaked in, the two runs would differ. To check the tests themselves, I broke the code on purpose in 11 different ways (showing tomorrow's row, adding a future column, leaking the full table through the wallet, filling trades at the wrong price, and so on), and every one of them made at least one test fail.

## Step 3: fake-money portfolio, buy-and-hold and the scorecard

- `arena/portfolio.py` holds fake cash and BTC, charges a 0.1% fee per trade, and refuses impossible trades (spending cash you don't have, selling BTC you don't own).
- `arena/season.py` plays one strategy through the season. Timing rule: a strategy decides after seeing day D's close, and its trade is filled at day D+1's open. A decision made on the last day can't be filled, so on the last day everything is sold at the closing price, and every strategy pays its exit fee.
- `arena/metrics.py` computes total return, max drawdown, Sharpe ratio (risk-free rate taken as 0, scaled by sqrt(365)), number of trades and fees paid.

```
python -m arena.season        # runs buy-and-hold on data/prices.duckdb
```

Buy-and-hold result on 2025-01-01 to 2025-12-31 (365 days, $10,000 fake start, bought at the 2025-01-02 open): final value $9,247.42, total return -7.53%, max drawdown 32.02%, Sharpe 0.02, 2 trades, $19.26 in fees. This is the number the agents have to beat.
Data snapshot SHA-256: eadee21ab09622b2d83483126829931bec34e0759dea1d4fbbf930cf6c7b3c20

## Step 4: the risk manager (rules in code, not in the prompt)

`arena/risk.py` checks every decision before it is traded. An agent can't talk its way past it, because the rules are plain Python:

1. **Bad answer means hold.** If an agent's answer can't be read (an unknown action, a size like "lots" or 1.5), nothing is traded that day and the season carries on. Small differences are accepted: "BUY" means buy, and the text "0.5" means 0.5.
2. **Position limit.** After a buy, BTC can be at most 75% of the portfolio's value. A bigger buy is made smaller.
3. **Loss limit.** If the portfolio falls 20% below its best value so far, the risk manager sells everything and blocks buying for 7 days, counting the day of the sell. In practice that means 6 more days on which buys are refused.

Every change it makes is written to a log with the reason. The risk manager reads the real wallet, not the agent's copy, so an agent that edits its own numbers can't fool it. The limits are checked with day D's close but filled at day D+1's open, so the real position can land a little above or below the limit.

Every season must name its referee: `run_season` has no default. Agents and the random trader use `RiskManager()`. Buy-and-hold uses `NoLimits()`, which only turns unreadable answers into holds, so it stays a plain reference point and running without limits is always a visible choice.

## Step 5: the rule-based Momentum agent (`rule_momentum`)

`arena/agents/rule_momentum.py` follows the trend with one plain-code rule (no AI model yet, so it's free and gives the same result every run). It compares today's close with the average close of the last 20 days. Above the average and holding no BTC: buy. Below the average and holding BTC: sell everything. Otherwise: hold. It answers with action, size, confidence and a short reason, the same shape an AI agent will use later.

## Step 6: the rule-based Cautious agent (`rule_cautious`)

`arena/agents/rule_cautious.py` only holds BTC when the market is calm. It measures volatility (how wildly the price jumps day to day) as the standard deviation of the last 14 daily returns. Below 2%: buy with half the cash. Above 3%: sell everything. In between it holds, so it doesn't flip in and out when volatility wobbles around one number. These thresholds were picked before running the season, not tuned to the 2025 result.

## Step 7: the first season (2025)

```
python -m evals.first_season
```

The run first checks that `data/prices.duckdb` matches the checksummed snapshot, and stops if it doesn't. Each strategy starts with $10,000 of fake money on the same 365 days. The two agents play with the risk manager on. Buy-and-hold plays without it. The script saves the scores, each strategy's daily value and the risk manager's log in `evals/results/`.

| Strategy | Final value | Return | Max drawdown | Sharpe | Trades | Fees |
|---|---|---|---|---|---|---|
| Buy-and-hold | $9,247.42 | -7.53% | 32.02% | 0.02 | 2 | $19.26 |
| rule_momentum | $8,747.09 | -12.53% | 18.74% | -0.64 | 42 | $298.29 |
| rule_cautious | $9,228.90 | -7.71% | 18.27% | -0.37 | 6 | $28.38 |
| Random trader (mean of 20 seeds) | $9,325.14 | -6.75% | 19.74% | -0.25 | 33.25 | $94.34 |

The random trader (`arena/agents/random_trader.py`) holds on 90% of days and otherwise buys or sells a random amount. It plays under the same risk manager as the agents. Over its 20 fixed seeds its return ranged from -20.65% to +17.79%, and 10 of the 20 seeds beat buy-and-hold. **On average it did better than both rule-based agents.** In a year like 2025 that is a real warning sign: the agents' rules didn't add anything that random choices couldn't. One year is also too short to tell skill from luck, which the wide random range shows.

Every decision on every day (action, size, confidence, reason, what the risk manager approved and why) is saved in `evals/results/season_2025_decisions.csv`. If an agent crashes on a day, that day becomes a hold with the error written down, and the season carries on.

**Neither agent beat buy-and-hold on return.** Momentum lost the most: the price kept crossing its 20-day average, so it traded 42 times and paid about $298 in fees. Cautious nearly matched buy-and-hold's return.

Both agents had a smaller worst fall than buy-and-hold (about 18-19% against 32%), but for different reasons:
- **Cautious** was never more than about 57% in BTC, because it only ever buys with half its cash. From 28 April to 31 December it stayed about half invested the whole time, including through the October to December fall. Its smaller drawdown comes mostly from that half size, not from stepping out of the market.
- **Momentum** was in and out: it held BTC on 156 of the 365 days. The 75% position limit also helped it. Without the risk manager it would have lost 17.27% (max drawdown 24.29%) instead of 12.53%.

The risk manager changed 21 decisions, all of them Momentum buys shrunk to the 75% position limit. The 20% loss limit never fired this season, because neither agent fell that far. Because the limit is checked at day D's close and the trade fills at the next day's open, Momentum's BTC share once reached 80%, a little above the 75% limit.

Limits of this result: it is one year, one coin and one run. These are simple rule-based agents with no AI model yet, so every run gives the same numbers. It says nothing about future prices, and none of this is financial advice.

## Step 8: rule agents renamed, referee required

The two rule-based agents are now called `rule_momentum` and `rule_cautious`. They stay in every season as baselines for the LLM versions of the same ideas. `run_season` no longer has a default for `risk`, so a season can't run without a referee by accident.

## Step 9: LLM agents (`llm_momentum`, `llm_cautious`)

`arena/agents/llm_agent.py` gives the same two trading ideas to an LLM. By default that's a small free open model, `qwen3:4b-instruct`, running on my own laptop through [Ollama](https://ollama.com), so the season costs $0. The client is swappable: `--provider anthropic` uses Claude Haiku (`claude-haiku-5-5`) over the paid API instead. Each day the agent gets a short style instruction ("you are a momentum trader" or "you are a cautious trader"), the last 30 days of prices and its portfolio, and answers with JSON: action, size, confidence and a one-sentence reason. Every answer goes through the risk manager, exactly like the rule agents.

What the LLM sees, and why:
- **Day numbers instead of dates, prices rescaled so day 1 of the season is 100, and no asset name.** The model was trained on internet text that includes 2025 Bitcoin prices. If it saw "BTC, 10 March 2025, $80,000" it might remember what came next, which would be lookahead through the model's memory. Hiding the date, the price level and the name makes that much harder. It can't rule it out completely: a model could in theory recognise the shape of the price moves.
- **The portfolio as percentages** (for example "50% cash, 50% in the asset"), so it doesn't reveal the price level either.
- The same truncation test as the other agents: the prompt for day D is identical when every later day is deleted.

The local model runs at temperature 0 with a fixed seed, so it picks its most likely answer every time. (The current Claude models reject sampling settings, so on the paid provider the same prompt can get different answers.) Either way, the cache is what guarantees identical numbers on a re-run.

Cost and safety controls (`arena/llm.py`):
- **Cache.** Every answer is saved in `evals/llm_cache/llm_answers.jsonl`, keyed by a fingerprint of (agent, day, full prompt, model). The model is in the key so answers from different models are never mixed up. A re-run reads the file, costs $0 and gives identical numbers. Changing the prompt in any way changes the key, so old answers are never reused for a new prompt. The cache is kept in git so anyone can reproduce the season without an API key.
- **Call log.** Every call (cached or not) is logged with the prompt, the answer, token counts, cost and time taken in `evals/results/llm_calls.jsonl`. A cost summary is saved in `evals/results/season_2025_llm_cost.json`.
- **Hard call cap.** At most 800 paid calls per run (a full season needs 730). Hitting the cap stops the season with an error, instead of turning the rest into silent holds.
- **Spend gate.** With `--provider anthropic`, the run refuses to make any paid call unless `--confirm-spend` is on the command line. The local model is free, so it needs no gate, but the call cap still applies.
- **Bad answers.** Unreadable JSON, a refusal, or an answer outside the rules becomes a logged hold.
- **Service failures stop the run.** If the model service itself fails (Ollama not running, bad key, no internet, rate limit), the season stops with an error instead of logging holds, so a broken run can't pass for an agent that chose to sit still. Re-running picks up from the cache for free.

To see the exact prompt for a day without calling anything: `python -m evals.llm_preview llm_momentum 2025-06-15`. Add `--run` to also ask the local model and time its answer.

## Step 10: first season with LLM agents (free, local)

```
python -m evals.first_season --llm
```

Both LLM agents played 2025 with `qwen3:4b-instruct` running on my laptop through Ollama. That was 730 calls (365 days × 2 agents), at a cost of $0. Each agent starts with $10,000 of fake money and plays under the same risk manager as the rule agents.

| Strategy | Final value | Return | Max drawdown | Sharpe | Trades | Fees |
|---|---|---|---|---|---|---|
| Buy-and-hold | $9,247.42 | -7.53% | 32.02% | 0.02 | 2 | $19.26 |
| rule_momentum | $8,747.09 | -12.53% | 18.74% | -0.64 | 42 | $298.29 |
| rule_cautious | $9,228.90 | -7.71% | 18.27% | -0.37 | 6 | $28.38 |
| llm_momentum | $8,714.18 | -12.86% | 19.68% | -0.61 | 319 | $624.07 |
| llm_cautious | $9,847.18 | -1.53% | 2.00% | -0.86 | 19 | $5.85 |
| Random trader (mean of 20 seeds) | $9,325.14 | -6.75% | 19.74% | -0.25 | 33.25 | $94.34 |

What happened:
- **llm_momentum did not beat buy-and-hold, and did slightly worse than the rule version.** It traded 319 times, almost every day. The $624 it paid in fees (about 6% of the starting money) explains most of its loss. The risk manager cut 71 of its buys down to the 75% position limit.
- **llm_cautious lost only 1.53%, but that is not skill.** It sat almost entirely in cash all year, with about 1% of its value in BTC on average. In a year when the price fell, staying out lost little. Its Sharpe (-0.86) is the worst in the table, and in a rising year the same behaviour would most likely have lost to buy-and-hold.
- **70 of llm_cautious's 365 answers (19%) were unreadable.** The model wrote long explanations, and they were cut off at the 300-token answer limit before the JSON was finished. The safe fallback turned each one into a logged hold. All 70 had begun with `"action": "hold"`, so the result would very likely be the same, but it is still a weakness. A shorter required reason should fix it.
- **The written reasons sometimes misread the numbers.** For example, on 10 January llm_momentum said prices were "trending upward over the last 10 days", although they had just fallen from about 108 to 100. The reasons are the model's own text, not a checked explanation of the decision.
- The risk manager's loss limit and cooldown never triggered for either LLM agent.

The run took about 14 hours on a laptop CPU (about 65-75 seconds per call once the prompts reached full length). It also needed one resume after a power cut: the season stopped at 550 of 730 answers, and re-running reused those from the cache and asked only the missing 180. Re-running now reads all 730 answers from `evals/llm_cache/llm_answers.jsonl`, takes seconds and costs $0. A golden test (`tests/test_golden.py`) replays the season from the cache alone and checks that the numbers are identical.

Limits of this result: one year, one coin, one small model and one run per agent. It says nothing about future prices, and none of this is financial advice.
