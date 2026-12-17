"""How often does Whisper hear a question well enough for the Q&A to answer the right one?

20 fixed questions about real logged decisions. Each one is spoken, transcribed by Whisper,
and passed to the Q&A's question reader. Every question ends in one of three ways:
- right:   the Q&A picked exactly the agent and day the question was about
- refused: the Q&A said it couldn't tell (no date, no agent, ...), so you'd just ask again
- wrong:   the Q&A answered about a DIFFERENT decision. This is the dangerous case.

Three ways to speak the questions:
    python -m evals.voice_check --source tts        # Windows reads them (pyttsx3), no microphone needed
    python -m evals.voice_check --source tts-hard   # same, but faster, every installed voice in turn,
                                                    # and background hiss (10 dB SNR) added
    python -m evals.voice_check --source mic        # you read each one aloud into the microphone

A synthetic voice is clean and has no accent, so "tts" is an easy best case and "tts-hard" a
harder one. Neither is a real person: "mic" with your own voice is the honest test. Results: evals/results/voice_check/<source>.csv and report.md.
Free and offline (needs: pip install -r requirements-voice.txt).
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from arena import voice
from arena.qa import QuestionNotUnderstood, find_decision, load_seasons

OUT = Path("evals/results/voice_check")
SOURCES = ("tts", "tts-hard", "mic")
HARD_RATE = 230    # words per minute: faster than the 175 used for "tts"
HARD_SNR_DB = 10   # speech only 10 dB louder than the hiss: a noisy room

# (question as a person would say it, agent it is about, date it is about)
QUESTIONS = [
    ("Why did the news agent sell on 13 November 2023?", "llm_news", "2023-11-13"),
    ("Why did the news agent buy on the 5th of December 2023?", "llm_news", "2023-12-05"),
    ("What did the news agent do on October 3rd, 2023?", "llm_news", "2023-10-03"),
    ("Why did the news agent sell on 7 December 2023?", "llm_news", "2023-12-07"),
    ("Why did the chart agent buy on December 2nd, 2023?", "llm_chart", "2023-12-02"),
    ("Why did the chart agent sell on 11 December 2023?", "llm_chart", "2023-12-11"),
    ("What did the chart agent do on the 25th of November 2023?", "llm_chart", "2023-11-25"),
    ("Why did the chart agent sell on November 26, 2023?", "llm_chart", "2023-11-26"),
    ("Why did LLM cautious sell on 16 October 2023?", "llm_cautious", "2023-10-16"),
    ("Why did LLM cautious sell on December 15th, 2023?", "llm_cautious", "2023-12-15"),
    ("What did LLM cautious do on 22 August 2025?", "llm_cautious", "2025-08-22"),
    ("Why did LLM momentum buy on 7 November 2025?", "llm_momentum", "2025-11-07"),
    ("Why did LLM momentum sell on April 6th, 2025?", "llm_momentum", "2025-04-06"),
    ("What did LLM momentum do on the 15th of May 2025?", "llm_momentum", "2025-05-15"),
    ("Why did rule momentum sell on 21 February 2025?", "rule_momentum", "2025-02-21"),
    ("Why did rule momentum buy on February 20th, 2025?", "rule_momentum", "2025-02-20"),
    ("Why did rule momentum sell on 18 August 2025?", "rule_momentum", "2025-08-18"),
    ("Why did rule cautious buy on April 3rd, 2025?", "rule_cautious", "2025-04-03"),
    ("Why did rule cautious sell on 2 March 2025?", "rule_cautious", "2025-03-02"),
    ("What did buy and hold do on January 1st, 2025?", "buy-and-hold", "2025-01-01"),
]


def outcome(heard: str, agent: str, date: str, decisions) -> str:
    try:
        row = find_decision(heard, decisions)
    except QuestionNotUnderstood:
        return "refused"
    right = row["strategy"] == agent and f"{row['date']:%Y-%m-%d}" == date
    return "right" if right else "wrong"


def run(source: str, whisper_model: str, seconds: float) -> pd.DataFrame:
    decisions, _prices = load_seasons()
    transcriber = voice.Transcriber(whisper_model)
    speaker = voice.Speaker() if source == "tts" else None
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (question, agent, date) in enumerate(QUESTIONS, 1):
            if source == "tts":
                wav = Path(tmp) / f"q{i}.wav"
                speaker.save(question, wav)
                audio = str(wav)
            elif source == "tts-hard":
                from faster_whisper import decode_audio

                wav = Path(tmp) / f"q{i}.wav"
                voice.Speaker(rate=HARD_RATE, voice_number=i).save(question, wav)
                audio = voice.add_noise(decode_audio(str(wav), sampling_rate=voice.SAMPLE_RATE),
                                        snr_db=HARD_SNR_DB, seed=i)
            else:
                input(f"\n{i}/{len(QUESTIONS)}  Press Enter, then read aloud:\n    {question}")
                audio = voice.record(seconds)
            try:
                heard = transcriber.transcribe(audio)
            except voice.NothingHeard:
                heard = ""
            result = outcome(heard, agent, date, decisions) if heard else "refused"
            print(f"{i:>2}. {result:<7} heard: {heard}")
            rows.append({"question": question, "agent": agent, "date": date, "heard": heard,
                         "outcome": result})
    return pd.DataFrame(rows)


def report(results: dict) -> str:
    lines = ["# Voice check: does Whisper hear the question well enough?", "",
             f"{len(QUESTIONS)} fixed questions about real logged decisions. faster-whisper on CPU.", "",
             "| voice | right | refused (ask again) | wrong decision |", "|---|---|---|---|"]
    for source, df in results.items():
        counts = df["outcome"].value_counts()
        lines.append(f"| {source} | {counts.get('right', 0)}/{len(df)} | {counts.get('refused', 0)} "
                     f"| {counts.get('wrong', 0)} |")
    lines += ["", "tts = a Windows voice reading the questions (clean, no accent: an easy best case).",
              f"tts-hard = faster speech ({HARD_RATE} words/min), each installed Windows voice in turn, "
              f"and background hiss at {HARD_SNR_DB} dB SNR. Still synthetic: not a person.",
              "mic = a person reading them into a laptop microphone.",
              "'wrong decision' is the case that matters most: the answer would be about another day or agent."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--whisper-model", default=voice.DEFAULT_MODEL)
    parser.add_argument("--seconds", type=float, default=7)
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    df = run(args.source, args.whisper_model, args.seconds)
    df.to_csv(OUT / f"{args.source}.csv", index=False)
    results = {s: pd.read_csv(OUT / f"{s}.csv", keep_default_na=False)
               for s in SOURCES if (OUT / f"{s}.csv").exists()}
    (OUT / "report.md").write_text(report(results), encoding="utf-8")
    print("\n" + report(results))


if __name__ == "__main__":
    main()
