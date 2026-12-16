"""Week 4 season: the News agent and the Chart agent on Q4 2023 (free, local models).

Why Q4 2023? The news dataset covers it fully (it stops in early 2025), and it is the
rising-market quarter we already tested the other agents on, so the numbers compare.

Models (Ollama, on this computer, $0, temperature 0, seed 42):
- llm_news:  qwen3:4b-instruct (the same text model as the other LLM agents)
- llm_chart: qwen3-vl:4b-instruct (the vision version of the same model family)

Every answer is cached in evals/llm_cache/week4.jsonl, so a stopped run carries on where
it stopped, and a finished run replays for free. Baselines and the random trader are
played on the same days for comparison.

    python -m evals.week4_season --estimate
    python -m evals.week4_season --days 3                     # short trial: first 3 days only
    python -m evals.week4_season                              # both agents, all 92 days
    python -m evals.week4_season --agents llm_news            # one agent only
    python -m evals.week4_season --run 1                      # repeat run 1 (temperature 0.7)
    python -m evals.week4_season --summary                    # spread over all finished runs

Repeat runs: one temperature-0 run is a single sample. `--run N` plays the season again at
temperature 0.7 with seed N (the same settings as the Week 3 repeat runs in multi_run.py),
so the answers can vary. Each run has its own answer file (evals/llm_cache/week4_runs/run_N.jsonl)
and its own results folder (evals/results/week4/run_N/), so it never mixes with the main run
and a stopped run carries on from its saved answers.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from arena import llm
from arena.agents.llm_agent import ChartAgent, NewsAgent
from arena.metrics import summarize
from arena.news import load_news
from arena.prices import load_rising_prices
from arena.risk import RiskManager
from arena.season import run_season
from evals.first_season import DEFAULT_LOCAL_MODEL, play_season
from evals.multi_run import status_counts, with_retries

VISION_MODEL = "qwen3-vl:4b-instruct"
CACHE = Path("evals/llm_cache/week4.jsonl")
OUT = Path("evals/results/week4")
AGENTS = ("llm_news", "llm_chart")
SECONDS_PER_ANSWER = {"llm_news": 70, "llm_chart": 100}   # measured in the full temperature-0 run
RUN_TEMPERATURE = 0.7                                     # same as the Week 3 repeat runs, not tuned
RUN_CACHE_DIR = Path("evals/llm_cache/week4_runs")


def run_settings(run: int) -> dict:
    """Where run `run` keeps its answers and results, and its model settings.
    Run 0 is the main run (temperature 0, seed 42); run N >= 1 is a repeat run."""
    if run < 0:
        raise ValueError("--run must be 0 (the main run) or more")
    if run == 0:
        return {"cache": CACHE, "out": OUT, "temperature": 0, "seed": 42}
    return {"cache": RUN_CACHE_DIR / f"run_{run}.jsonl", "out": OUT / f"run_{run}",
            "temperature": RUN_TEMPERATURE, "seed": run}


def make_agent(name: str, news: pd.DataFrame, text_model: str, vision_model: str, settings: dict = None):
    s = settings or run_settings(0)
    if name == "llm_news":
        client = llm.OllamaClient(text_model, temperature=s["temperature"], seed=s["seed"])
        gw = llm.LLMGateway(client, cache_path=s["cache"], log_path=s["out"] / "llm_calls_news.jsonl")
        return NewsAgent(gw, news), gw
    client = llm.OllamaClient(vision_model, timeout=600, temperature=s["temperature"], seed=s["seed"])
    gw = llm.LLMGateway(client, cache_path=s["cache"], log_path=s["out"] / "llm_calls_chart.jsonl")
    return ChartAgent(gw), gw


def model_seconds(cache_path: Path, agent: str, days) -> float:
    """Total time the model spent on this agent's answers for these days (from the cache)."""
    wanted = {str(d) for d in days}
    total = 0.0
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["agent"] == agent and e["day"] in wanted:
                total += e.get("seconds", 0.0)
    return total


def write_report(scores, per_seed, rows, quarantined, days, out: Path = OUT, run: int = 0) -> str:
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(quarantined, columns=["day", "headline", "patterns"]).to_csv(out / "quarantined.csv", index=False)
    bh = float(scores.loc[scores["strategy"] == "buy-and-hold", "total_return_%"].iloc[0])
    title = f"# Week 4: News and Chart agents, Q4 2023 ({days} days)"
    if run:
        title += f", repeat run {run} (temperature {RUN_TEMPERATURE}, seed {run})"
    lines = [title, "",
             "Fake money, one coin (BTC), a rising quarter. Past results say nothing about future "
             "prices. Not financial advice.", "",
             "| Strategy | Return | Max drawdown | Sharpe | Trades | Fees |", "|---|---|---|---|---|---|"]
    for d in scores.to_dict("records"):
        lines.append(f"| {d['strategy']} | {d['total_return_%']:+.2f}% | {d['max_drawdown_%']:.2f}% | "
                     f"{d['sharpe']} | {d['num_trades']} | ${d['fees_paid']} |")
    lines += ["", f"Random trader over {len(per_seed)} seeds: worst {per_seed['total_return_%'].min():+.2f}%, "
                  f"best {per_seed['total_return_%'].max():+.2f}%.", "",
              "| Agent | Beat buy-and-hold | Beat cash | Random runs beaten | Answers ok / retried / error | Model time | Seconds per answer |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['agent']} ({r['model']}) | {'yes' if r['return'] > bh else 'no'} | "
                     f"{'yes' if r['return'] > 0 else 'no'} | {r['beaten']}/{len(per_seed)} | "
                     f"{r['ok']} / {r['retried']} / {r['error']} | {r['minutes']:.0f} min | {r['per_answer']:.0f} s |")
    lines += ["", f"Headlines quarantined by the injection filter during the season: {len(quarantined)} "
                  "(listed in quarantined.csv; these are real headlines, so each one is a false alarm "
                  "unless it really was an injection attempt)."]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def spread_report(out: Path = OUT) -> str:
    """How much the results move between runs: run 0 (temperature 0) plus every repeat run
    that has finished (has a scores.csv). Writes spread.csv (one row per agent per run) and spread.md."""
    tables = {0: out / "scores.csv"}
    for path in sorted(out.glob("run_*/scores.csv")):
        tables[int(path.parent.name.split("_")[1])] = path
    rows = []
    for run, path in sorted(tables.items()):
        if not path.exists():
            continue
        df = pd.read_csv(path).set_index("strategy")
        for agent in AGENTS:
            if agent in df.index:
                rows.append({"agent": agent, "run": run,
                             "return_%": float(df.loc[agent, "total_return_%"]),
                             "trades": int(df.loc[agent, "num_trades"]),
                             "buy_and_hold_%": float(df.loc["buy-and-hold", "total_return_%"])})
    runs = pd.DataFrame(rows, columns=["agent", "run", "return_%", "trades", "buy_and_hold_%"])
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "spread.csv", index=False)
    lines = ["# Week 4 agents over repeat runs, Q4 2023", "",
             "Run 0 = temperature 0. Runs 1+ = temperature 0.7, seed = run number. "
             "Fake money, one coin, not financial advice.", "",
             "| Agent | Run 0 | Repeat runs | Worst | Best | Average (all runs) | Spread (std) | Beat buy-and-hold |",
             "|---|---|---|---|---|---|---|---|"]
    for agent, g in runs.groupby("agent", sort=False):
        r0 = g.loc[g["run"] == 0, "return_%"]
        first = f"{r0.iloc[0]:+.2f}%" if len(r0) else "-"
        bh = g["buy_and_hold_%"].iloc[0]
        std = f"{g['return_%'].std():.2f} pts" if len(g) > 1 else "-"
        lines.append(f"| {agent} | {first} | {int((g['run'] > 0).sum())} | "
                     f"{g['return_%'].min():+.2f}% | {g['return_%'].max():+.2f}% | {g['return_%'].mean():+.2f}% | "
                     f"{std} | {int((g['return_%'] > bh).sum())} of {len(g)} |")
    text = "\n".join(lines) + "\n"
    (out / "spread.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description="Week 4: News + Chart agents on Q4 2023 (free, local).")
    parser.add_argument("--estimate", action="store_true", help="print the expected time and stop")
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--days", type=int, default=None, help="only the first N days (a short trial)")
    parser.add_argument("--text-model", default=DEFAULT_LOCAL_MODEL)
    parser.add_argument("--vision-model", default=VISION_MODEL)
    parser.add_argument("--run", type=int, default=0,
                        help="0 = the main run (temperature 0); N >= 1 = repeat run N (temperature 0.7, seed N)")
    parser.add_argument("--summary", action="store_true",
                        help="write the spread over run 0 and all finished repeat runs, then stop")
    args = parser.parse_args()
    if args.summary:
        print(spread_report())
        return
    settings = run_settings(args.run)
    out, cache = settings["out"], settings["cache"]

    prices = load_rising_prices()
    if args.days:
        prices = prices.iloc[:args.days].reset_index(drop=True)
    days = len(prices)
    total = sum(days * SECONDS_PER_ANSWER[a] for a in args.agents)
    print(f"Run {args.run}: temperature {settings['temperature']}, seed {settings['seed']}, answers in {cache}.")
    print(f"{days} days x {len(args.agents)} agent(s) = {days * len(args.agents)} answers (+ any retries), "
          f"about {total / 3600:.1f} h if nothing is cached. Cost: $0 (local models).")
    if args.estimate:
        return

    news = load_news()
    scores, _, _, _, per_seed = play_season(prices)
    rows, quarantined = [], []
    for name in args.agents:
        agent, gw = make_agent(name, news, args.text_model, args.vision_model, settings)
        result = with_retries(lambda: run_season(prices, agent, risk=RiskManager(), name=name), name)
        score = summarize(result)
        scores = pd.concat([scores, pd.DataFrame([score])], ignore_index=True)
        out.mkdir(parents=True, exist_ok=True)
        result.decisions.assign(strategy=name).to_csv(out / f"decisions_{name}.csv", index=False)
        seconds = model_seconds(cache, name, prices["date"])
        counts = status_counts(result.decisions)
        rows.append({"agent": name, "model": gw.client.model_id.removeprefix("ollama:"),
                     "return": score["total_return_%"],
                     "beaten": int((per_seed["total_return_%"] < score["total_return_%"]).sum()),
                     **counts, "minutes": seconds / 60,
                     "per_answer": seconds / max(sum(counts.values()), 1)})
        if name == "llm_news":
            quarantined = agent.quarantined
    print(write_report(scores, per_seed, rows, quarantined, days, out, args.run))


if __name__ == "__main__":
    main()
