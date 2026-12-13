"""Multi-run eval: play each LLM agent several times on a short window, to see the spread.

Run it with:
    python -m evals.multi_run --estimate   # only prints the expected time; calls nothing
    python -m evals.multi_run              # plays every run that isn't finished yet
    python -m evals.multi_run --runs 2     # only runs 1 and 2 (about 6 hours instead of 9)

Why: an LLM can answer the same question differently, so one season could be lucky or
unlucky. We play the same window RUNS times at temperature 0.7 (the model may pick a less
likely word, so answers vary), with a different seed for each run, and report the worst,
best and average result, not just the best one.

Sized for a laptop CPU: only Q1 2025 (1 Jan to 31 Mar, 90 days), so each run is
2 agents x 90 days = 180 calls.

"Caching off", but resumable:
- No repeat run ever reuses the main answer cache (evals/llm_cache/llm_answers.jsonl).
- Each run saves its own answers in evals/llm_cache/q1_runs/run_N.jsonl. If the laptop
  sleeps or Ollama stops, the call fails, the script waits and tries again a few times,
  and if it still fails it stops. Running the same command again skips finished runs and
  carries on the unfinished one from its own saved answers: nothing is asked twice.

The baselines (buy-and-hold, rule agents, random trader over 20 seeds) and the main
temperature-0 LLM agents are also played on the same 90 days. The temperature-0 answers
are all in the main cache already, so that part is free and calls no model.

Results go to evals/results/q1/: baselines.csv, random_seeds.csv and one folder per run.
Then `python -m evals.multi_run_report` writes the report.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from arena import llm
from arena.agents.llm_agent import LLMAgent
from arena.metrics import summarize
from arena.prices import load_verified_prices
from arena.risk import RiskManager
from arena.season import run_season
from evals.first_season import DEFAULT_LOCAL_MODEL, LLM_CACHE, play_season

WINDOW = ("2025-01-01", "2025-03-31")   # Q1 2025, 90 days
RUNS = 3
TEMPERATURE = 0.7                       # chosen before any repeat run was played, not tuned
AGENTS = ("llm_momentum", "llm_cautious")
OUT = Path("evals/results/q1")
RUN_CACHE_DIR = Path("evals/llm_cache/q1_runs")
RETRIES = 5            # tries per run before giving up (e.g. the laptop went to sleep)
RETRY_WAIT_SECONDS = 60


def window_prices(prices: pd.DataFrame, window=WINDOW) -> pd.DataFrame:
    start, end = (pd.Timestamp(d) for d in window)
    return prices[(prices["date"] >= start) & (prices["date"] <= end)].reset_index(drop=True)


def run_dir(n: int) -> Path:
    return OUT / f"run_{n}"


def run_cache(n: int) -> Path:
    return RUN_CACHE_DIR / f"run_{n}.jsonl"


def is_finished(n: int) -> bool:
    return (run_dir(n) / "scores.csv").exists()


def answers_saved(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) if path.exists() else 0


def seconds_per_call(cache_path: Path = LLM_CACHE, window=WINDOW) -> float:
    """Average time of one answer on THIS computer, measured from the main run's saved answers
    for the same days (each saved answer records how long it took)."""
    entries = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    start, end = (pd.Timestamp(d) for d in window)
    times = [e["seconds"] for e in entries if start <= pd.Timestamp(e["day"]) <= end]
    if not times:
        raise ValueError("No saved answers for this window to time from")
    return sum(times) / len(times)


def estimate(days: int, per_call: float, runs=range(1, RUNS + 1)) -> dict:
    """Expected time for the calls that are still missing (finished answers are skipped)."""
    calls_per_run = days * len(AGENTS)
    missing = sum(0 if is_finished(n) else max(calls_per_run - answers_saved(run_cache(n)), 0) for n in runs)
    return {"calls_per_run": calls_per_run, "missing_calls": missing,
            "seconds_per_call": round(per_call, 1), "hours": round(missing * per_call / 3600, 1)}


def play_baselines(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baselines, rule agents, random seeds and the temperature-0 LLM agents, on the window.

    The LLM part replays the main cache only (CacheOnlyClient), so it is free."""
    gateway = llm.LLMGateway(llm.CacheOnlyClient(f"ollama:{DEFAULT_LOCAL_MODEL}"),
                             cache_path=LLM_CACHE, log_path=OUT / "main_replay_calls.jsonl")
    extra = [(name, LLMAgent(name, gateway), RiskManager) for name in AGENTS]
    scores, _, _, _, per_seed = play_season(prices, extra_lineup=extra)
    scores = scores.replace({"strategy": {a: f"{a} (temp 0)" for a in AGENTS}})
    return scores, per_seed


def play_run(prices: pd.DataFrame, n: int, client) -> pd.DataFrame:
    """One repeat run: both LLM agents, sharing one gateway with this run's own answer file."""
    folder = run_dir(n)
    folder.mkdir(parents=True, exist_ok=True)
    gateway = llm.LLMGateway(client, cache_path=run_cache(n), log_path=folder / "llm_calls.jsonl")
    scores, decisions = [], []
    for name in AGENTS:
        result = run_season(prices, LLMAgent(name, gateway), name=name, risk=RiskManager())
        scores.append({"run": n, **summarize(result)})
        decisions.append(result.decisions.assign(strategy=name))
    answers = [json.loads(x) for x in run_cache(n).read_text(encoding="utf-8").splitlines() if x.strip()]
    pd.concat(decisions, ignore_index=True).to_csv(folder / "decisions.csv", index=False)
    (folder / "llm_summary.json").write_text(json.dumps({
        "model": client.model_id,
        "answers": len(answers),
        "seconds_of_model_time": round(sum(a["seconds"] for a in answers), 1),
        "cost_usd": round(sum(a["cost_usd"] for a in answers), 4),
        "cut_off_by_agent": {a: llm.count_cut_off(e for e in answers if e["agent"] == a) for a in AGENTS},
    }, indent=2) + "\n")
    table = pd.DataFrame(scores)
    table.to_csv(folder / "scores.csv", index=False)  # written last: its presence means "finished"
    return table


def play_run_with_retries(prices, n, make_client, retries=RETRIES, wait=RETRY_WAIT_SECONDS, sleep=time.sleep):
    """Play run n; if the model service fails (sleep, Ollama restart), wait and resume."""
    for attempt in range(1, retries + 1):
        try:
            return play_run(prices, n, make_client(n))
        except llm.LLMServiceFailed as err:
            print(f"  run {n}, try {attempt} of {retries} failed: {err}")
            if attempt == retries:
                raise
            print(f"  waiting {wait} s, then carrying on from the {answers_saved(run_cache(n))} saved answers")
            sleep(wait)


def ollama_client(n: int):
    return llm.OllamaClient(DEFAULT_LOCAL_MODEL, temperature=TEMPERATURE, seed=n)


def main():
    parser = argparse.ArgumentParser(description="Repeat LLM runs on Q1 2025 (free, local).")
    parser.add_argument("--estimate", action="store_true", help="print the expected time and stop")
    parser.add_argument("--runs", type=int, default=RUNS, help=f"how many repeat runs (default {RUNS})")
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be 1 or more")
    runs = range(1, args.runs + 1)

    prices = window_prices(load_verified_prices())
    est = estimate(len(prices), seconds_per_call(), runs)
    print(f"Window {WINDOW[0]} to {WINDOW[1]} ({len(prices)} days). {args.runs} runs x {est['calls_per_run']} calls.")
    print(f"Calls still to make: {est['missing_calls']}, at about {est['seconds_per_call']} s each "
          f"(measured on this computer) = about {est['hours']} hours. Cost: $0 (local model).")
    if args.estimate:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    scores, per_seed = play_baselines(prices)
    scores.to_csv(OUT / "baselines.csv", index=False)
    per_seed.to_csv(OUT / "random_seeds.csv", index=False)
    print("Baselines and temperature-0 agents done (from the cache, $0).")

    for n in runs:
        if is_finished(n):
            print(f"Run {n}: already finished, skipped.")
            continue
        print(f"Run {n}: playing ({answers_saved(run_cache(n))} answers already saved) ...")
        started = time.time()
        table = play_run_with_retries(prices, n, ollama_client)
        print(f"Run {n} done in {(time.time() - started) / 60:.0f} min:")
        print(table[["strategy", "total_return_%", "max_drawdown_%", "num_trades"]].to_string(index=False))
    print("All runs finished. Next: python -m evals.multi_run_report")


if __name__ == "__main__":
    main()
