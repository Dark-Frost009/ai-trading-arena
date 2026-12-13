"""Count how many saved LLM answers were cut off at the answer-length limit.

Run it with:
    python -m evals.cut_off_count                                  # the main answer cache
    python -m evals.cut_off_count evals/llm_cache/runs/run_1.jsonl # any other answer file

A cut-off answer usually has unfinished JSON, so the risk manager turns it into a hold.
Answers saved since this was added carry the model's own done_reason ("length" means cut
off). Older answers don't, so for those we count an answer that used the whole token limit.
It reads files only and costs nothing.
"""

import json
import sys
from pathlib import Path

from arena.llm import count_cut_off

DEFAULT_FILE = Path("evals/llm_cache/llm_answers.jsonl")


def count_file(path: Path) -> dict:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {agent: count_cut_off(e for e in entries if e["agent"] == agent)
            for agent in sorted({e["agent"] for e in entries})}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    for agent, c in count_file(path).items():
        note = (f" ({c['cut_off_inferred_from_tokens']} of them inferred from the token count)"
                if c["cut_off_inferred_from_tokens"] else "")
        print(f"{agent}: {c['cut_off']} of {c['answers']} answers cut off{note}")


if __name__ == "__main__":
    main()
