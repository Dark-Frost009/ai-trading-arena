"""Count, and show, the saved LLM answers that were cut off at the answer-length limit.

Run it with:
    python -m evals.cut_off_count                                   # the main answer cache
    python -m evals.cut_off_count evals/llm_cache/before_fix/q1_runs/run_1.jsonl --examples 2

A cut-off answer usually has unfinished JSON, so the risk manager turns it into a hold.
Answers saved since done_reason was recorded carry the model's own reason ("length" means
cut off). Older answers don't, so for those we count an answer that used the whole token
limit (LEGACY_MAX_ANSWER_TOKENS). --examples N prints the start and end of N cut-off answers,
which shows WHY they were cut off. It reads files only and costs nothing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from arena.llm import count_cut_off, was_cut_off

DEFAULT_FILE = Path("evals/llm_cache/llm_answers.jsonl")


def read_answers(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_file(path: Path) -> dict:
    entries = read_answers(path)
    return {agent: count_cut_off(e for e in entries if e["agent"] == agent)
            for agent in sorted({e["agent"] for e in entries})}


def describe(path: Path) -> list[str]:
    """Per agent: the done_reasons, how many were cut off, and the output tokens they used."""
    entries = read_answers(path)
    lines = []
    for agent in sorted({e["agent"] for e in entries}):
        mine = [e for e in entries if e["agent"] == agent]
        cut = [e for e in mine if was_cut_off(e)]
        ok = [e["output_tokens"] for e in mine if not was_cut_off(e)]
        reasons = dict(Counter(e.get("done_reason", "not recorded") for e in mine))
        lines.append(f"{agent}: {len(cut)} of {len(mine)} answers cut off; done_reason {reasons}; "
                     f"cut-off answers used {sorted({e['output_tokens'] for e in cut}) or '-'} output tokens; "
                     f"finished answers used at most {max(ok) if ok else '-'} (average {round(sum(ok) / len(ok)) if ok else '-'})")
    return lines


def examples(path: Path, n: int) -> list[str]:
    out = []
    for e in [e for e in read_answers(path) if was_cut_off(e)][:n]:
        text = e["response"]
        out.append(f"--- {e['agent']} {e['day'][:10]}: {e['output_tokens']} tokens, {len(text.split())} words, "
                   f"done_reason {e.get('done_reason', 'not recorded')}\n"
                   f"start: {text[:180]!r}\nend:   ...{text[-160:]!r}")
    return out


def main():
    parser = argparse.ArgumentParser(description="Count and show cut-off LLM answers (free).")
    parser.add_argument("files", nargs="*", default=[str(DEFAULT_FILE)])
    parser.add_argument("--examples", type=int, default=0, help="show N cut-off answers")
    args = parser.parse_args()
    for f in args.files:
        print(f"== {f}")
        print("\n".join(describe(Path(f))))
        if args.examples:
            print("\n".join(examples(Path(f), args.examples)))


if __name__ == "__main__":
    main()
