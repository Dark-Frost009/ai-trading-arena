"""Step 4 of the cut-off fix: the before/after answer-quality table."""

import json
from pathlib import Path

from evals import answer_quality as aq

GOOD = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "Calm."})
CUT = '{"action": "hold", "reason": "I hold. I hold. I'


def entry(agent, day, response, version=None, retry=None, done="stop", model=aq.TEMP0_MODEL):
    e = {"agent": agent, "day": day, "model": model, "response": response, "done_reason": done,
         "output_tokens": 300 if done == "length" else 40}
    if version:
        e["prompt_version"] = version
    if retry:
        e["retry"] = retry
    return e


def write(path: Path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def test_counts_ok_retried_and_error_per_agent_and_run(tmp_path):
    main = tmp_path / "main.jsonl"
    write(main, [
        entry("llm_cautious", "2025-01-01", CUT, done="length"),               # v1: error
        entry("llm_cautious", "2025-01-02", GOOD),                             # v1: ok
        entry("llm_cautious", "2024-12-31", CUT, done="length"),               # outside window
        entry("llm_cautious", "2025-01-01", CUT, "v2", done="length"),         # v2: retried
        entry("llm_cautious", "2025-01-01", GOOD, "v2", retry=1),
        entry("llm_cautious", "2025-01-02", "nope", "v2"),                     # v2: error
        entry("llm_cautious", "2025-01-02", "still nope", "v2", retry=1),
        entry("llm_momentum", "2025-01-01", GOOD, "v2"),
    ])
    runs_v2 = tmp_path / "runs"
    write(runs_v2 / "run_1.jsonl", [entry("llm_cautious", "2025-01-01", GOOD, "v2",
                                          model="ollama:x@temperature=0.7,seed=1")])
    quarters = {"Q": {"window": ("2025-01-01", "2025-01-31"),
                      "runs": {"v1": tmp_path / "none", "v2": runs_v2}}}
    df = aq.table(main, quarters).set_index(["fix", "run", "agent"])
    before = df.loc[("before", "temp 0", "llm_cautious")]
    assert (before["days"], before["cut_off"], before["unusable"], before["retried"], before["error"]) == (2, 1, 1, 0, 1)
    after = df.loc[("after", "temp 0", "llm_cautious")]
    assert (after["days"], after["cut_off"], after["unusable"], after["retried"], after["error"]) == (2, 1, 2, 1, 1)
    assert after["error_%"] == 50.0
    assert df.loc[("after", "run 1", "llm_cautious")]["error"] == 0
    assert ("before", "temp 0", "llm_momentum") not in df.index      # no v1 momentum answers here
    assert "| after | temp 0 | llm_cautious | 2 | 1 | 2 | 1 | 1 | 50.0 | 0 | 0 |" in aq.markdown(df.reset_index())


def test_trimmed_and_other_script_reasons_are_counted(tmp_path):
    long = json.dumps({"action": "hold", "size": 0, "confidence": 0.9, "reason": "x" * 200})
    mixed = json.dumps({"action": "hold", "size": 0, "confidence": 0.9, "reason": "No trade needed to避免 a loss."})
    main = tmp_path / "main.jsonl"
    write(main, [entry("llm_cautious", "2025-01-01", long, "v2"),
                 entry("llm_cautious", "2025-01-02", mixed, "v2"),
                 entry("llm_cautious", "2025-01-03", GOOD, "v2")])
    quarters = {"Q": {"window": ("2025-01-01", "2025-01-31"), "runs": {"v1": tmp_path / "a", "v2": tmp_path / "b"}}}
    row = aq.table(main, quarters).iloc[0]
    assert (row["days"], row["error"], row["trimmed"], row["other_script"]) == (3, 0, 1, 1)
    assert not aq.other_script("Prices fell 5%; I hold — café")


def test_real_before_fix_numbers():
    """The real answers saved before the fix: all problems are llm_cautious cut-offs."""
    df = aq.table()
    before = df[df["fix"] == "before"].set_index(["quarter", "run", "agent"])["error"].to_dict()
    assert before == {
        ("Q1 2025", "temp 0", "llm_momentum"): 0, ("Q1 2025", "temp 0", "llm_cautious"): 14,
        ("Q1 2025", "run 1", "llm_momentum"): 0, ("Q1 2025", "run 1", "llm_cautious"): 13,
        ("Q1 2025", "run 2", "llm_momentum"): 0, ("Q1 2025", "run 2", "llm_cautious"): 14,
        ("Q4 2023", "temp 0", "llm_momentum"): 0, ("Q4 2023", "temp 0", "llm_cautious"): 21,
        ("Q4 2023", "run 1", "llm_momentum"): 0, ("Q4 2023", "run 1", "llm_cautious"): 20,
        ("Q4 2023", "run 2", "llm_momentum"): 0, ("Q4 2023", "run 2", "llm_cautious"): 15,
    }
    assert (df[df["fix"] == "before"]["cut_off"] == df[df["fix"] == "before"]["error"]).all()
