"""Ask an agent why it made a decision, by typing (voice comes in the next step).

    python -m evals.ask "Why did the news agent sell on 9 November 2023?"
    python -m evals.ask "What did llm cautious do on 2025-03-03?" --llm    # friendlier wording, Ollama
    python -m evals.ask                                                     # keep asking until a blank line

Answers come from the saved decision logs (evals/results/...), and only use prices up to the
decision day. --llm asks a free local model (Ollama) to reword the answer; if it adds a number
that isn't in the facts, its wording is thrown away and the plain answer is shown.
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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="your question; leave out to ask several in a row")
    parser.add_argument("--llm", action="store_true", help="reword the answer with a local Ollama model")
    parser.add_argument("--model", default=DEFAULT_LOCAL_MODEL, help="Ollama model for --llm")
    args = parser.parse_args(argv)

    decisions, prices = load_seasons()
    wording = ollama_wording(args.model) if args.llm else None
    print(DISCLAIMER)
    if args.question:
        print(reply(args.question, decisions, prices, wording))
        return
    while True:
        question = input("\nYour question (blank line to stop): ").strip()
        if not question:
            break
        print(reply(question, decisions, prices, wording))


if __name__ == "__main__":
    main()
