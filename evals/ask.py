"""Ask an agent why it made a decision, by typing or by voice.

    python -m evals.ask "Why did the news agent sell on 9 November 2023?"
    python -m evals.ask "What did llm cautious do on 2025-03-03?" --llm    # friendlier wording, Ollama
    python -m evals.ask                                                     # keep asking until a blank line
    python -m evals.ask --voice                                             # speak; Enter to record, blank to stop
    python -m evals.ask --audio question.wav                                # a recorded question from a file
    python -m evals.ask --voice --speak                                     # also read the answer aloud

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


def show_typed(answer: str, speaker) -> None:
    print(answer)
    if speaker:
        speaker.say(answer.split("\n[note:")[0])  # the note is for the screen only


def show(heard: str, answer: str, speaker) -> None:
    print(f"Heard: {heard}")
    show_typed(answer, speaker)


def voice_loop(transcriber, answer_text, seconds: float, speaker=None) -> None:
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
        show(heard, answer, speaker)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="your question; leave out to ask several in a row")
    parser.add_argument("--llm", action="store_true", help="reword the answer with a local Ollama model")
    parser.add_argument("--model", default=DEFAULT_LOCAL_MODEL, help="Ollama model for --llm")
    parser.add_argument("--voice", action="store_true", help="ask with the microphone")
    parser.add_argument("--audio", help="a .wav file with a spoken question")
    parser.add_argument("--seconds", type=float, default=7, help="recording length for --voice")
    parser.add_argument("--speak", action="store_true", help="read the answer aloud (Windows voice, offline)")
    parser.add_argument("--whisper-model", default="base.en", help="faster-whisper model size")
    args = parser.parse_args(argv)

    decisions, prices = load_seasons()
    wording = ollama_wording(args.model) if args.llm else None
    answer_text = lambda q: reply(q, decisions, prices, wording)
    print(DISCLAIMER)

    if args.voice or args.audio:
        from arena import voice

        transcriber = voice.Transcriber(args.whisper_model)
        speaker = voice.Speaker() if args.speak else None
        if args.audio:
            try:
                heard, answer = voice.ask_by_voice(transcriber, answer_text, args.audio)
                show(heard, answer, speaker)
            except voice.NothingHeard as err:
                print(f"Sorry: {err}")
        else:
            voice_loop(transcriber, answer_text, args.seconds, speaker)
        return

    speaker = None
    if args.speak:
        from arena import voice

        speaker = voice.Speaker()
    if args.question:
        show_typed(answer_text(args.question), speaker)
        return
    while True:
        question = input("\nYour question (blank line to stop): ").strip()
        if not question:
            break
        show_typed(answer_text(question), speaker)

if __name__ == "__main__":
    main()
