"""Multi-run eval: play each LLM agent several times on a short window, to see the spread.

Run it with:
    python -m evals.multi_run --estimate   # only prints the expected time; calls nothing
    python -m evals.multi_run              # plays every run that isn't finished yet
    python -m evals.multi_run --runs 2     # only runs 1 and 2 (about 6 hours instead of 9)
    python -m evals.multi_run --period rising --runs 2 --estimate   # the rising-market check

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
are asked live (free, local) and saved in the main answer cache, so that part resumes too.

Cut-off fix (prompt v2): the agents now use the fixed prompt. The results and answers from
before the fix are kept in evals/results/before_fix/ and evals/llm_cache/before_fix/.

Results go to evals/results/q1/: baselines.csv, random_seeds.csv and one folder per run.
Then `python -m evals.multi_run_report` writes the report.

--period rising plays the same thing on the second frozen snapshot, Q4 2023 (1 Oct to
31 Dec 2023, 92 days, BTC up about 57%), saved in evals/results/rising/.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from arena import llm
from arena.agents.llm_agent import CURRENT_PROMPT, LLMAgent
from arena.metrics import summarize
from arena.prices import load_rising_prices, load_verified_prices
from arena.risk import RiskManager
from arena.season import run_season
from evals.first_season import DEFAULT_LOCAL_MODEL, LLM_CACHE, play_season

WINDOW = ("2025-01-01", "2025-03-31")   # Q1 2025, 90 days
RUNS = 3
TEMPERATURE = 0.7                       # chosen before any repeat run was played, not tuned
ALL_AGENTS = ("llm_momentum", "llm_cautious")
AGENTS = ALL_AGENTS     # the agents played with the current prompt; --agents can pick fewer
OUT = Path("evals/results/q1")
RUN_CACHE_DIR = Path("evals/llm_cache/q1_runs")
RETRIES = 5            # tries per run before giving up (e.g. the laptop went to sleep)
RETRY_WAIT_SECONDS = 60
PROMPT_VERSION = CURRENT_PROMPT   # v2 = after the cut-off fix (see arena/agents/llm_agent.py)
TEMP0_LIVE = True      # prompt v2 answers are not cached for any period yet: ask them (free, local)

# The two periods. "q1" is the falling quarter; "rising" is the rising-market check.
PERIODS = {
    "q1": {"window": ("2025-01-01", "2025-03-31"), "out": Path("evals/results/q1"),
           "cache_dir": Path("evals/llm_cache/q1_runs"), "temp0_live": True},
    "rising": {"window": ("2023-10-01", "2023-12-31"), "out": Path("evals/results/rising"),
               "cache_dir": Path("evals/llm_cache/rising_runs"), "temp0_live": True},
}


def use_period(name: str) -> None:
    """Point every function in this file at one period's dates and folders."""
    global WINDOW, OUT, RUN_CACHE_DIR, TEMP0_LIVE
    p = PERIODS[name]
    WINDOW, OUT, RUN_CACHE_DIR, TEMP0_LIVE = p["window"], p["out"], p["cache_dir"], p["temp0_live"]


def period_prices(name: str) -> pd.DataFrame:
    """The checked prices for a period: Q1 is cut from the 2025 data, rising has its own file."""
    if name == "rising":
        return load_rising_prices()
    return window_prices(load_verified_prices(), PERIODS[name]["window"])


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


def _entries(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def seconds_per_call(cache_path: Path | None = None, window=None) -> float:
    """Average time of one answer on THIS computer, measured from saved answers
    (each saved answer records how long it took). Q1 uses the main run's answers for the
    same days; the rising period has none yet, so it uses the Q1 repeat runs' answers."""
    window, cache_path = window or WINDOW, cache_path or LLM_CACHE
    start, end = (pd.Timestamp(d) for d in window)
    # Cut-off answers are left out: they ran to the token limit and took about twice as long,
    # which the fixed prompt should no longer do.
    times = [e["seconds"] for e in _entries(cache_path)
             if start <= pd.Timestamp(e["day"]) <= end and not llm.was_cut_off(e)]
    if not times:
        times = [e["seconds"] for f in sorted(Path("evals/llm_cache/before_fix/q1_runs").glob("run_*.jsonl"))
                 for e in _entries(f) if not llm.was_cut_off(e)]
    if not times:
        raise ValueError("No saved answers to time from")
    return sum(times) / len(times)


def temp0_answers_saved(cache_path: Path | None = None, window=None) -> int:
    """How many temperature-0 answers for this period's days are already in the main cache."""
    window, cache_path = window or WINDOW, cache_path or LLM_CACHE
    start, end = (pd.Timestamp(d) for d in window)
    return sum(1 for e in _entries(cache_path) if e["model"] == f"ollama:{DEFAULT_LOCAL_MODEL}"
               and llm.prompt_version(e) == PROMPT_VERSION and e["agent"] in AGENTS and start <= pd.Timestamp(e["day"]) <= end)


def estimate(days: int, per_call: float, runs=range(1, RUNS + 1)) -> dict:
    """Expected time for the calls that are still missing (finished answers are skipped)."""
    calls_per_run = days * len(AGENTS)
    missing = sum(0 if is_finished(n) else max(calls_per_run - answers_saved(run_cache(n)), 0) for n in runs)
    temp0_missing = max(calls_per_run - temp0_answers_saved(), 0) if TEMP0_LIVE else 0
    missing += temp0_missing
    return {"calls_per_run": calls_per_run, "missing_calls": missing, "temp0_missing": temp0_missing,
            "seconds_per_call": round(per_call, 1), "hours": round(missing * per_call / 3600, 1)}


def play_baselines(prices: pd.DataFrame, client=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baselines, rule agents, random seeds and the temperature-0 LLM agents, on the window.

    By default the LLM part replays the main cache only (CacheOnlyClient), so it is free.
    For a period with no cached answers, pass the real temperature-0 client: new answers
    are saved in the main cache as they arrive, so a stopped run resumes."""
    client = client or llm.CacheOnlyClient(f"ollama:{DEFAULT_LOCAL_MODEL}")
    gateway = llm.LLMGateway(client, cache_path=LLM_CACHE, log_path=OUT / "main_replay_calls.jsonl")
    extra = [(name, LLMAgent(name, gateway, version=PROMPT_VERSION), RiskManager) for name in AGENTS]
    # Agents left out with --agents are not re-asked: their temperature-0 answers from before
    # the fix (prompt v1) are replayed from the cache for free and labelled "old prompt".
    old = [a for a in ALL_AGENTS if a not in AGENTS]
    if old:
        replay = llm.LLMGateway(llm.CacheOnlyClient(f"ollama:{DEFAULT_LOCAL_MODEL}"), cache_path=LLM_CACHE,
                                log_path=OUT / "old_prompt_replay_calls.jsonl")
        extra += [(f"{a} (old prompt)", LLMAgent(a, replay, version="v1"), RiskManager) for a in old]
    scores, _, _, decisions, per_seed = play_season(prices, extra_lineup=extra)
    OUT.mkdir(parents=True, exist_ok=True)
    # Kept so the answer-quality report can count "ok" / "retried" / "error" days for temp 0.
    decisions[decisions["strategy"].isin(AGENTS)].to_csv(OUT / "temp0_decisions.csv", index=False)
    labels = {a: f"{a} (temp 0)" for a in AGENTS}
    labels.update({f"{a} (old prompt)": f"{a} (temp 0, old prompt)" for a in old})
    scores = scores.replace({"strategy": labels})
    return scores, per_seed


def play_run(prices: pd.DataFrame, n: int, client) -> pd.DataFrame:
    """One repeat run: both LLM agents, sharing one gateway with this run's own answer file."""
    folder = run_dir(n)
    folder.mkdir(parents=True, exist_ok=True)
    gateway = llm.LLMGateway(client, cache_path=run_cache(n), log_path=folder / "llm_calls.jsonl")
    scores, decisions = [], []
    for name in AGENTS:
        result = run_season(prices, LLMAgent(name, gateway, version=PROMPT_VERSION), name=name,
                            risk=RiskManager())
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
        # Days per agent whose answer was fine first time ("ok"), fine after one retry
        # ("retried"), or still unusable after the retry ("error": no trade, counted apart).
        "answer_status_by_agent": {a: status_counts(d) for a, d in zip(AGENTS, decisions)},
    }, indent=2) + "\n")
    table = pd.DataFrame(scores)
    table.to_csv(folder / "scores.csv", index=False)  # written last: its presence means "finished"
    return table


def status_counts(decisions: pd.DataFrame) -> dict:
    counts = decisions["answer_status"].value_counts().to_dict() if len(decisions) else {}
    return {k: int(counts.get(k, 0)) for k in ("ok", "retried", "error")}


def with_retries(play, label: str, retries=RETRIES, wait=RETRY_WAIT_SECONDS, sleep=time.sleep):
    """Call play(); if the model service fails (sleep, Ollama restart), wait and try again.
    Every answer received so far is saved, so each new try carries on where the last stopped."""
    for attempt in range(1, retries + 1):
        try:
            return play()
        except llm.LLMServiceFailed as err:
            print(f"  {label}, try {attempt} of {retries} failed: {err}")
            if attempt == retries:
                raise
            print(f"  waiting {wait} s, then carrying on from the saved answers")
            sleep(wait)


def play_run_with_retries(prices, n, make_client, retries=RETRIES, wait=RETRY_WAIT_SECONDS, sleep=time.sleep):
    """Play run n; if the model service fails (sleep, Ollama restart), wait and resume."""
    return with_retries(lambda: play_run(prices, n, make_client(n)), f"run {n}", retries, wait, sleep)


def ollama_client(n: int):
    return llm.OllamaClient(DEFAULT_LOCAL_MODEL, temperature=TEMPERATURE, seed=n)


def main():
    parser = argparse.ArgumentParser(description="Repeat LLM runs on Q1 2025 (free, local).")
    parser.add_argument("--estimate", action="store_true", help="print the expected time and stop")
    parser.add_argument("--runs", type=int, default=RUNS, help=f"how many repeat runs (default {RUNS})")
    parser.add_argument("--period", choices=sorted(PERIODS), default="q1",
                        help="q1 = Q1 2025 (falling, default); rising = Q4 2023 (rising)")
    parser.add_argument("--agents", nargs="+", choices=ALL_AGENTS, default=list(ALL_AGENTS),
                        help="which LLM agents to ask with the current prompt (default both); "
                             "the others replay their old answers for free")
    args = parser.parse_args()
    use_period(args.period)
    global AGENTS
    AGENTS = tuple(a for a in ALL_AGENTS if a in args.agents)
    if args.runs < 0:
        raise SystemExit("--runs must be 0 or more (0 = only the baselines and temperature-0 agents)")
    runs = range(1, args.runs + 1)

    prices = period_prices(args.period)
    est = estimate(len(prices), seconds_per_call(), runs)
    print(f"Window {WINDOW[0]} to {WINDOW[1]} ({len(prices)} days). {args.runs} runs x {est['calls_per_run']} calls.")
    print(f"Calls still to make: {est['missing_calls']}, at about {est['seconds_per_call']} s each "
          f"(measured on this computer) = about {est['hours']} hours. Cost: $0 (local model).")
    if TEMP0_LIVE:
        print(f"  of which {est['temp0_missing']} are the temperature-0 answers (not cached yet for this period).")
    print("  Plus one extra call for each unusable answer (the retry); before the fix that was "
          "up to about 1 in 5 llm_cautious answers.")
    if args.estimate:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    if TEMP0_LIVE:
        temp0 = llm.OllamaClient(DEFAULT_LOCAL_MODEL)   # temperature 0, seed 42, same as the main season
        print(f"Temperature-0 agents: playing ({temp0_answers_saved()} answers already saved) ...")
        scores, per_seed = with_retries(lambda: play_baselines(prices, temp0), "temperature-0 agents")
    else:
        scores, per_seed = play_baselines(prices)
    scores.to_csv(OUT / "baselines.csv", index=False)
    per_seed.to_csv(OUT / "random_seeds.csv", index=False)
    print("Baselines and temperature-0 agents done ($0).")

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
