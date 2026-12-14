"""Answer quality, before and after the cut-off fix: how many LLM answers could be used?

    python -m evals.answer_quality        # writes evals/results/answer_quality.md and .csv

For every LLM agent, every run (temperature 0, run 1, run 2, ...) and both quarters, it
counts, per day:
- cut off: the first answer stopped at the token limit (done_reason "length")
- unusable: the first answer could not be used (cut off, not JSON, a field missing or wrong)
- retried: the first answer was unusable, the one retry was fine (prompt v2 only)
- error: still unusable (v2: after the retry; v1: there was no retry). No trade happened.
  Before the fix these days were silently counted as "hold".
- trimmed: the decision was fine, but the reason hit the 200-character cap of the new
  schema and was cut mid-word (the model often ignores "at most 25 words").
- other script: the reason contains non-Latin characters (the model sometimes slips into
  Chinese for a word). Cosmetic, but worth knowing when you read the reasons.

It reads only saved answer files, never calls a model, and costs nothing.
"Before" = prompt v1 answers; "after" = prompt v2 answers (see arena/agents/llm_agent.py).
"""

import json
from pathlib import Path

import pandas as pd

from arena import llm
from arena.agents.llm_agent import answer_problem
from evals.first_season import DEFAULT_LOCAL_MODEL, LLM_CACHE

AGENTS = ("llm_momentum", "llm_cautious")
TEMP0_MODEL = f"ollama:{DEFAULT_LOCAL_MODEL}"
OUT = Path("evals/results")

# (quarter, days, where the temperature-0 answers are, where each repeat run's answers are)
QUARTERS = {
    "Q1 2025": {"window": ("2025-01-01", "2025-03-31"),
                "runs": {"v1": Path("evals/llm_cache/before_fix/q1_runs"), "v2": Path("evals/llm_cache/q1_runs")}},
    "Q4 2023": {"window": ("2023-10-01", "2023-12-31"),
                "runs": {"v1": Path("evals/llm_cache/before_fix/rising_runs"), "v2": Path("evals/llm_cache/rising_runs")}},
}


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def day_status(first: dict, retry: dict | None, version: str) -> str:
    """ok / retried / error for one agent-day, from its saved answer(s)."""
    if answer_problem(first["response"], first.get("done_reason")) is None:
        return "ok"
    if version != "v1" and retry is not None \
            and answer_problem(retry["response"], retry.get("done_reason")) is None:
        return "retried"
    return "error"


def reason_of(entry: dict) -> str:
    try:
        answer = json.loads(entry["response"])
    except (json.JSONDecodeError, TypeError):
        return ""
    return str(answer.get("reason", "")) if isinstance(answer, dict) else ""


def other_script(text: str) -> bool:
    """True if the text has letters outside the Latin alphabet (e.g. Chinese characters)."""
    return any(ch.isalpha() and ord(ch) > 0x24F for ch in text)


def quality(entries: list[dict], agent: str, version: str) -> dict:
    """Count one agent's answers in one run (entries already filtered to that run)."""
    mine = [e for e in entries if e["agent"] == agent and llm.prompt_version(e) == version]
    firsts = {e["day"]: e for e in mine if not e.get("retry")}
    retries = {e["day"]: e for e in mine if e.get("retry")}
    statuses = [day_status(firsts[d], retries.get(d), version) for d in sorted(firsts)]
    unusable = sum(answer_problem(f["response"], f.get("done_reason")) is not None for f in firsts.values())
    return {"days": len(firsts),
            "cut_off": sum(llm.was_cut_off(f) for f in firsts.values()),
            "unusable": unusable,
            "retried": statuses.count("retried"),
            "error": statuses.count("error"),
            # Only the new schema has the 200-character cap; old reasons were not trimmed.
            "trimmed": (None if version == "v1" else
                        sum(len(reason_of(f)) >= llm.REASON_MAX_CHARS for f in firsts.values())),
            "other_script": sum(other_script(reason_of(f)) for f in firsts.values())}


def in_window(entries: list[dict], window) -> list[dict]:
    start, end = window
    return [e for e in entries if start <= e["day"][:10] <= end]


def table(main_cache: Path = LLM_CACHE, quarters=QUARTERS) -> pd.DataFrame:
    main = read(main_cache)
    rows = []
    for quarter, q in quarters.items():
        for version, label in (("v1", "before"), ("v2", "after")):
            runs = {"temp 0": [e for e in in_window(main, q["window"]) if e["model"] == TEMP0_MODEL]}
            for f in sorted(Path(q["runs"][version]).glob("run_*.jsonl")):
                runs[f"run {f.stem.split('_')[1]}"] = read(f)
            for run, entries in runs.items():
                for agent in AGENTS:
                    counts = quality(entries, agent, version)
                    if counts["days"]:
                        rows.append({"quarter": quarter, "fix": label, "run": run, "agent": agent, **counts})
    df = pd.DataFrame(rows, columns=["quarter", "fix", "run", "agent", "days", "cut_off",
                                     "unusable", "retried", "error", "trimmed", "other_script"])
    df["error_%"] = (100 * df["error"] / df["days"]).round(1)
    return df


def markdown(df: pd.DataFrame) -> str:
    lines = ["# Answer quality before and after the cut-off fix", "",
             "Written by `python -m evals.answer_quality` from the saved answers (no model calls).", "",
             "- **cut off**: the first answer hit the token limit (300 before, 512 after).",
             "- **unusable**: the first answer could not be used (cut off, not JSON, field missing or wrong).",
             "- **retried**: unusable, but the one retry was fine (only after the fix).",
             "- **error**: still unusable. No trade happened that day. Before the fix there was",
             "  no retry, and these days were silently counted as holds.",
             "- **trimmed**: usable, but the reason hit the 200-character cap and was cut mid-word.",
             "- **other script**: the reason has non-Latin characters (the model slipped into Chinese).", ""]
    for quarter in df["quarter"].unique():
        lines += [f"## {quarter}", "", "| fix | run | agent | days | cut off | unusable | retried | error | error % | trimmed | other script |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in df[df["quarter"] == quarter].to_dict("records"):
            lines.append(f"| {r['fix']} | {r['run']} | {r['agent']} | {r['days']} | {r['cut_off']} | "
                         f"{r['unusable']} | {r['retried']} | {r['error']} | {r['error_%']} | "
                         f"{'-' if pd.isna(r['trimmed']) else int(r['trimmed'])} | {r['other_script']} |")
        if not (df[(df["quarter"] == quarter)]["fix"] == "after").any():
            lines.append("| after | - | - | not run yet | | | | | | | |")
        lines.append("")
    return "\n".join(lines)


def main():
    df = table()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "answer_quality.csv", index=False)
    (OUT / "answer_quality.md").write_text(markdown(df), encoding="utf-8")
    print(markdown(df))


if __name__ == "__main__":
    main()
