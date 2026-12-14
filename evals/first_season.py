"""The first season: every strategy plays 2025 with the same $10,000 of fake money.

Run it with:
    python -m evals.first_season          # baselines and rule agents only
    python -m evals.first_season --llm    # adds the two LLM agents, run FREE on this computer
                                          # by Ollama (default model qwen3:4b-instruct)
    python -m evals.first_season --llm --model qwen3:4b      # another local model
    python -m evals.first_season --llm --provider anthropic  # Claude Haiku (paid; cache only)
    python -m evals.first_season --llm --provider anthropic --confirm-spend   # allows paid calls

For the paid provider, any answer that is not already in the cache stops the run unless
--confirm-spend is given. Once every answer is cached, re-runs are free and identical.

It prints a scorecard and saves three files in evals/results/:
- season_2025_scores.csv   one row per strategy (return, drawdown, Sharpe, trades, fees)
- season_2025_equity.csv   each strategy's portfolio value on every day
- season_2025_risk_log.csv every time the risk manager changed an agent's decision, and why
- season_2025_decisions.csv every decision on every day: action, size, confidence, reason
- season_2025_random.csv    the random trader's score for each of its 20 seeds

The random trader is run once per seed (20 times). The scorecard shows its average,
and the printout shows the range from its worst to its best seed.

The agents and the random trader play under the risk manager. Buy-and-hold plays
with NoLimits, so it stays a plain reference point. Everything here is plain code:
without --llm no AI model is called, so it costs nothing and gives the same numbers every time.
"""

import argparse
import json

from pathlib import Path

import pandas as pd

from arena.agents.rule_cautious import rule_cautious
from arena.agents.rule_momentum import rule_momentum
from arena.agents.random_trader import SEEDS, make_random_trader
from arena.agents.llm_agent import LLMAgent
from arena import llm
from arena.metrics import summarize
from arena.prices import load_verified_prices
from arena.risk import NoLimits, RiskManager
from arena.season import all_cash, buy_and_hold, run_season

RESULTS_DIR = Path("evals/results")
LLM_CACHE = Path("evals/llm_cache/llm_answers.jsonl")   # kept in git, so anyone can re-run for $0
LLM_LOG = RESULTS_DIR / "llm_calls.jsonl"

DEFAULT_LOCAL_MODEL = "qwen3:4b-instruct"

# For the cost estimate: a typical call and a worst case (long prompt, longest allowed answer).
TYPICAL_TOKENS = (900, 60)    # (input, output) per call
WORST_TOKENS = (1500, 400)

# Plain-code reference points that every agent is compared with (no risk manager).
BASELINES = ("buy-and-hold", "all-cash")

# (name, strategy, referee). A fresh referee is made for every run.
LINEUP = [
    ("buy-and-hold", buy_and_hold, NoLimits),
    ("all-cash", all_cash, NoLimits),
    ("rule_momentum", rule_momentum, RiskManager),
    ("rule_cautious", rule_cautious, RiskManager),
]


def play_random(prices: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    """Run the random trader once per seed, under the same risk manager as the agents."""
    rows = []
    for seed in seeds:
        result = run_season(prices, make_random_trader(seed), name=f"random-seed-{seed}",
                            risk=RiskManager())
        rows.append({"seed": seed, **summarize(result)})
    return pd.DataFrame(rows)


def random_summary(per_seed: pd.DataFrame) -> dict:
    """One scorecard row for the random trader: the average over all seeds."""
    numbers = ["final_value", "total_return_%", "max_drawdown_%", "sharpe", "num_trades", "fees_paid"]
    row = {"strategy": f"random (mean of {len(per_seed)})", "start_value": per_seed["start_value"].iloc[0]}
    row.update({k: round(float(per_seed[k].mean()), 2) for k in numbers})
    return row


def play_season(prices: pd.DataFrame, seeds=SEEDS, extra_lineup=()):
    """Run every strategy in LINEUP plus the random trader.

    Returns (scores, equity, risk_log, decisions, random_per_seed) as tables.
    """
    scores, equity, risk_rows, decisions = [], [], [], []
    for name, strategy, referee in list(LINEUP) + list(extra_lineup):
        risk = referee()
        result = run_season(prices, strategy, name=name, risk=risk)
        scores.append(summarize(result))
        equity.append(result.equity.assign(strategy=name))
        decisions.append(result.decisions.assign(strategy=name))
        for note in risk.log:
            risk_rows.append({"strategy": name, "date": note.date, "asked": str(note.asked),
                              "approved": str(note.approved), "reason": note.reason})
    risk_log = pd.DataFrame(risk_rows, columns=["strategy", "date", "asked", "approved", "reason"])
    per_seed = play_random(prices, seeds)
    scores.append(random_summary(per_seed))
    return (pd.DataFrame(scores), pd.concat(equity, ignore_index=True), risk_log,
            pd.concat(decisions, ignore_index=True), per_seed)


def llm_lineup(gateway, version: str = "v1"):
    """The two LLM agents, sharing one gateway (one cache, one log, one call cap).

    The 2025 season was played with prompt v1 (before the cut-off fix), so it uses v1 by
    default: that way it still replays from the cache at $0 and gives the same numbers."""
    return [(name, LLMAgent(name, gateway, version=version), RiskManager)
            for name in ("llm_momentum", "llm_cautious")]


def print_estimate(days: int, client):
    calls = 2 * days
    if client.price_per_mtok == llm.FREE:
        print(f"LLM: {client.model_id}, running on this computer. Cost: $0. "
              f"{calls} calls if nothing is cached (hard cap {llm.MAX_CALLS_PER_RUN}).\n")
        return
    price = client.price_per_mtok
    typical = llm.estimate_cost(calls, *TYPICAL_TOKENS, price)
    worst = llm.estimate_cost(min(calls, llm.MAX_CALLS_PER_RUN), *WORST_TOKENS, price)
    capped = llm.estimate_cost(llm.MAX_CALLS_PER_RUN, *WORST_TOKENS, price)
    print(f"LLM cost estimate ({client.model_id}, ${price['input']}/M input, "
          f"${price['output']}/M output tokens):")
    print(f"  {calls} calls if nothing is cached. Typical about ${typical:.2f}, worst case about ${worst:.2f}.")
    print(f"  Hard cap: {llm.MAX_CALLS_PER_RUN} paid calls per run, so at most about ${capped:.2f}.")
    print("  Cached answers cost $0.\n")


def make_client(provider: str, model: str | None, confirm_spend: bool):
    """Pick the LLM. Local Ollama is free; the paid API needs --confirm-spend for new answers."""
    if provider == "ollama":
        return llm.OllamaClient(model or DEFAULT_LOCAL_MODEL)
    if provider == "anthropic":
        name = model or llm.ANTHROPIC_MODEL
        return llm.AnthropicClient(name) if confirm_spend else llm.NoSpendClient(f"anthropic:{name}")
    raise SystemExit(f"Unknown provider {provider!r}; use ollama or anthropic")


def main():
    parser = argparse.ArgumentParser(description="Play the 2025 season with fake money.")
    parser.add_argument("--llm", action="store_true", help="add the two LLM agents")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "anthropic"],
                        help="ollama = free local model (default); anthropic = paid Claude Haiku")
    parser.add_argument("--model", default=None, help="model name, e.g. qwen3:4b-instruct")
    parser.add_argument("--confirm-spend", action="store_true",
                        help="allow paid API calls for answers that are not cached yet")
    args = parser.parse_args()

    prices = load_verified_prices()  # stops if prices.duckdb was edited
    extra, gateway = [], None
    if args.llm:
        client = make_client(args.provider, args.model, args.confirm_spend)
        print_estimate(len(prices), client)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        LLM_LOG.unlink(missing_ok=True)  # the log describes this run only
        gateway = llm.LLMGateway(client, cache_path=LLM_CACHE, log_path=LLM_LOG)
        extra = llm_lineup(gateway)

    try:
        scores, equity, risk_log, decisions, per_seed = play_season(prices, extra_lineup=extra)
    except llm.StopSeason as err:
        print(f"Season stopped: {err}")
        if gateway is not None:
            print(f"New (not cached) calls this run: {gateway.paid_calls}, cost this run: ${gateway.cost_this_run:.4f}")
        raise SystemExit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS_DIR / "season_2025_scores.csv", index=False)
    equity.to_csv(RESULTS_DIR / "season_2025_equity.csv", index=False)
    risk_log.to_csv(RESULTS_DIR / "season_2025_risk_log.csv", index=False)
    decisions.to_csv(RESULTS_DIR / "season_2025_decisions.csv", index=False)
    per_seed.to_csv(RESULTS_DIR / "season_2025_random.csv", index=False)

    first, last = (pd.Timestamp(prices["date"].iloc[i]).date() for i in (0, -1))
    print(f"Season {first} to {last} ({len(prices)} days), $10,000 fake money each.\n")
    print(scores.to_string(index=False))
    baseline = scores.loc[scores["strategy"] == "buy-and-hold", "total_return_%"].iloc[0]
    print()
    r = per_seed["total_return_%"]
    print(f"Random trader over {len(per_seed)} seeds: return from {r.min()}% to {r.max()}%, "
          f"average {round(r.mean(), 2)}%. {int((r > baseline).sum())} of {len(r)} seeds beat buy-and-hold.")
    agent_names = [n for n, _, _ in list(LINEUP) + extra if n not in BASELINES]
    for _, row in scores[scores["strategy"].isin(agent_names)].iterrows():
        verdict = "beat" if row["total_return_%"] > baseline else "did NOT beat"
        print(f"{row['strategy']} {verdict} buy-and-hold on return "
              f"({row['total_return_%']}% vs {baseline}%).")
    print(f"\nRisk manager changed {len(risk_log)} agent decisions "
          f"({risk_log['reason'].str.split(':').str[0].value_counts().to_dict()}).")

    if gateway is not None:
        calls = [json.loads(line) for line in LLM_LOG.read_text(encoding="utf-8").splitlines()]
        summary = {
            "model": client.model_id,
            "calls": len(calls),
            "paid_calls_this_run": gateway.paid_calls,
            "cached_calls_this_run": gateway.cache_hits,
            "cost_this_run_usd": round(gateway.cost_this_run, 4),
            "cost_of_all_answers_usd": round(sum(c["original_cost_usd"] for c in calls), 4),
            "input_tokens": sum(c["input_tokens"] for c in calls),
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "seconds_waiting_this_run": round(sum(c["seconds"] for c in calls), 1),
            "seconds_per_new_call": round(sum(c["seconds"] for c in calls if not c["cached"])
                                          / max(gateway.paid_calls, 1), 2),
            # Answers cut off at the length limit (their JSON is usually unfinished -> a hold).
            "cut_off_by_agent": {agent: llm.count_cut_off(c for c in calls if c["agent"] == agent)
                                 for agent in sorted({c["agent"] for c in calls})},
        }
        (RESULTS_DIR / "season_2025_llm_cost.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("LLM usage:", summary)
    print(f"Files saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
