"""Ask an agent why it made a decision, by typing or by voice.

    python -m evals.ask "Why did the news agent sell on 9 November 2023?"
    python -m evals.ask "What did llm cautious do on 2025-03-03?" --llm    # friendlier wording, Ollama
    python -m evals.ask                                                     # keep asking until a blank line
    python -m evals.ask --voice                                             # speak; Enter to record, blank to stop
    python -m evals.ask --audio question.wav                                # a recorded question from a file

Answers come from the saved decision logs (evals/results/...), and only use prices up to the
decision day. --llm asks a free local model (Ollama) to reword the answer; if it adds a number
that isn't in the facts, its wording is thrown away and the plain answer is shown.
Voice needs: pip install -r requirements-voice.txt (faster-whisper runs offline, free).
"""

import argparse

from arena.qa import DISCLAIMER, QuestionNotUnderstood, answer_question, load_seasons, ollama_wording
from evals.first_season import DEFAULT_LOCAL_MODEL


def reply(question: str, decisions, prices, wording) -> str:
    try:
        result = answer_question(question, decisions, prices, wording=wording)
    except QuestionNotUnderstood as err:
        return f"Sorry: {err}"
    text = result["answer"]
    if result["wording_note"]:
        text += f"\n[note: {result['wording_note']}]"
    return text


def voice_loop(transcriber, answer_text, seconds: float) -> None:
    from arena import voice

    while True:
        if input(f"\nPress Enter, then speak for up to {seconds:g} seconds (type q to stop): ").strip():
            break
        print("Listening...")
        try:
            heard, answer = voice.ask_by_voice(transcriber, answer_text, voice.record(seconds))
        except voice.NothingHeard as err:
            print(f"Sorry: {err}")
            continue
        print(f"Heard: {heard}\n{answer}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="your question; leave out to ask several in a row")
    parser.add_argument("--llm", action="store_true", help="reword the answer with a local Ollama model")
    parser.add_argument("--model", default=DEFAULT_LOCAL_MODEL, help="Ollama model for --llm")
    parser.add_argument("--voice", action="store_true", help="ask with the microphone")
    parser.add_argument("--audio", help="a .wav file with a spoken question")
    parser.add_argument("--seconds", type=float, default=7, help="recording length for --voice")
    parser.add_argument("--whisper-model", default="base.en", help="faster-whisper model size")
    args = parser.parse_args(argv)

    decisions, prices = load_seasons()
    wording = ollama_wording(args.model) if args.llm else None
    answer_text = lambda q: reply(q, decisions, prices, wording)
    print(DISCLAIMER)

    if args.voice or args.audio:
        from arena import voice

        transcriber = voice.Transcriber(args.whisper_model)
        if args.audio:
            try:
                heard, answer = voice.ask_by_voice(transcriber, answer_text, args.audio)
                print(f"Heard: {heard}\n{answer}")
            except voice.NothingHeard as err:
                print(f"Sorry: {err}")
        else:
            voice_loop(transcriber, answer_text, args.seconds)
        return

    if args.question:
        print(answer_text(args.question))
        return
    while True:
        question = input("\nYour question (blank line to stop): ").strip()
        if not question:
            break
        print(answer_text(question))


if __name__ == "__main__":
    main()
