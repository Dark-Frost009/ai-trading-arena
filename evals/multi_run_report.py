"""The multi-run report: how much do the LLM agents' results change from run to run?

Run it with:
    python -m evals.multi_run_report                   # Q1 2025 (falling)
    python -m evals.multi_run_report --period rising   # Q4 2023 (rising)

It plays nothing and calls no model. It reads what `python -m evals.multi_run` saved in
evals/results/q1/ and writes evals/results/q1/report.md, with:
- the baselines on the same 90 days (buy-and-hold, rule agents, random trader),
- each LLM agent's temperature-0 result, and its worst, best and average over the
  repeat runs at temperature 0.7, and how many runs beat buy-and-hold,
- each run's model time, cost and cut-off answers.

The temperature-0 run is shown on its own and kept out of the spread, because it was
played with different settings. With fewer than 2 finished runs there is no spread to
report, and the report says so instead of inventing one.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

OUT = Path("evals/results/q1")
BASELINE = "buy-and-hold"
LABELS = {"q1": ("Q1 2025", "Q1 2025 only (90 days, a falling quarter)", Path("evals/results/q1")),
          "rising": ("Q4 2023", "Q4 2023 only (92 days, a rising quarter)", Path("evals/results/rising"))}
NOTE_END = ", one coin (BTC), fake money. Past results say nothing about future prices. Not financial advice."


def load_repeat_runs(out: Path = OUT) -> pd.DataFrame:
    """Every finished run's scores in one table (columns: run, strategy, total_return_%, ...)."""
    tables = [pd.read_csv(f) for f in sorted(out.glob("run_*/scores.csv"))]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["run", "strategy"])


def load_summaries(out: Path = OUT) -> list[dict]:
    rows = []
    for f in sorted(out.glob("run_*/llm_summary.json"), key=lambda p: int(p.parent.name.split("_")[1])):
        rows.append({"run": int(f.parent.name.split("_")[1]), **json.loads(f.read_text(encoding="utf-8"))})
    return rows


def spread(runs: pd.DataFrame, agent: str, baseline_return: float) -> dict:
    r = runs.loc[runs["strategy"] == agent, "total_return_%"]
    return {
        "agent": agent,
        "runs": len(r),
        "worst_%": float(r.min()) if len(r) else None,
        "best_%": float(r.max()) if len(r) else None,
        "mean_%": round(float(r.mean()), 2) if len(r) else None,
        # Standard deviation: how far a typical run is from the average. Needs 2+ runs.
        "std_pts": round(float(r.std()), 2) if len(r) >= 2 else None,
        "beat_buy_and_hold": int((r > baseline_return).sum()),
    }


def _pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:+.2f}%"


def build_report(baselines: pd.DataFrame, runs: pd.DataFrame, summaries: list[dict],
                 random_seeds: pd.DataFrame | None = None, period: str = "q1") -> str:
    title, note, _ = LABELS[period]
    base = baselines.set_index("strategy")
    if BASELINE not in base.index:
        raise ValueError("No buy-and-hold row in the baselines, so there is nothing to compare against")
    bh = float(base.loc[BASELINE, "total_return_%"])
    lines = [f"# Multi-run report: {title}", "", note + NOTE_END, "",
             "## The same days, played once (plain code, or the LLM agents at temperature 0)", "",
             "| Strategy | Return | Max drawdown | Trades |", "|---|---|---|---|"]
    for name, row in base.iterrows():
        lines.append(f"| {name} | {_pct(row['total_return_%'])} | {row['max_drawdown_%']:.2f}% | {row['num_trades']:g} |")
    if random_seeds is not None and len(random_seeds):
        r = random_seeds["total_return_%"]
        lines += ["", f"Random trader over {len(r)} seeds: worst {_pct(r.min())}, best {_pct(r.max())}, "
                      f"average {_pct(r.mean())}. This is the range that luck alone gives."]

    lines += ["", "## LLM agents over the repeat runs (temperature 0.7, seed = run number)", ""]
    agents = sorted(a for a in runs["strategy"].unique()) if len(runs) else []
    if not agents:
        lines.append("No repeat runs finished yet.")
    else:
        lines += ["| Agent | Temp 0 | Runs | Worst | Best | Average | Spread (std) | Beat buy-and-hold |",
                  "|---|---|---|---|---|---|---|---|"]
        for a in agents:
            s = spread(runs, a, bh)
            temp0 = base["total_return_%"].get(f"{a} (temp 0)")
            std = "-" if s["std_pts"] is None else f"{s['std_pts']:.2f} pts"
            lines.append(f"| {a} | {_pct(temp0)} | {s['runs']} | {_pct(s['worst_%'])} | {_pct(s['best_%'])} "
                         f"| {_pct(s['mean_%'])} | {std} | {s['beat_buy_and_hold']} of {s['runs']} |")
        lines.append("")
        cash = base["total_return_%"].get("all-cash")
        for a in agents:
            s = spread(runs, a, bh)
            line = f"- {a} beat buy-and-hold ({_pct(bh)}) in {s['beat_buy_and_hold']} of {s['runs']} runs"
            if cash is not None and not pd.isna(cash):
                r = runs.loc[runs["strategy"] == a, "total_return_%"]
                line += f", and beat simply holding cash ({_pct(cash)}) in {int((r > cash).sum())} of {s['runs']}"
            lines.append(line + ".")
        if any(spread(runs, a, bh)["runs"] < 2 for a in agents):
            lines.append("- Fewer than 2 runs for some agents: no spread can be measured for them yet.")

    lines += ["", "## Model time, cost and cut-off answers per run", ""]
    if not summaries:
        lines.append("No repeat runs finished yet.")
    else:
        lines += ["| Run | Model | Answers | Model time | Seconds per answer | Cost | Cut off (momentum / cautious) |",
                  "|---|---|---|---|---|---|---|"]
        for s in summaries:
            cut = s["cut_off_by_agent"]
            per = s["seconds_of_model_time"] / max(s["answers"], 1)
            lines.append(f"| {s['run']} | {s['model']} | {s['answers']} | {s['seconds_of_model_time'] / 60:.0f} min "
                         f"| {per:.1f} | ${s['cost_usd']:.2f} "
                         f"| {cut.get('llm_momentum', {}).get('cut_off', '-')} / "
                         f"{cut.get('llm_cautious', {}).get('cut_off', '-')} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Report the repeat runs of one period.")
    parser.add_argument("--period", choices=sorted(LABELS), default="q1")
    args = parser.parse_args()
    out = LABELS[args.period][2]
    baselines = pd.read_csv(out / "baselines.csv")
    seeds_file = out / "random_seeds.csv"
    seeds = pd.read_csv(seeds_file) if seeds_file.exists() else None
    text = build_report(baselines, load_repeat_runs(out), load_summaries(out), seeds, args.period)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out}/report.md")


if __name__ == "__main__":
    main()
