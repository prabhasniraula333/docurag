"""Ask Gemini the evaluation questions and print its final answers.

Run it before and after changing the prompt or the threshold in generate.py, and
compare. Excerpts of the PDF are sent to Google, so do not use a private document.
"""

import argparse
import re
import sys
import time

from app.rag.generate import NOT_FOUND_MESSAGE, generate_answer
from app.rag.llm import ask_gemini
from app.rag.pipeline import build_records, search
from scripts.eval_set import (
    BROAD,
    EVAL_SET,
    MORE_OFF_TOPIC,
    OFF_TOPIC,
    SIMULATION_SET,
)

TOP_K = 5  # the API's default
PAUSE_SECONDS = 4.5  # the free tier allows only a limited number of calls per minute
RETRY_SECONDS = 20
MAX_TRIES = 3

SPECIFIC = {"transformer": EVAL_SET, "simulation": SIMULATION_SET}


def ask_with_pauses(prompt: str) -> str:
    """Call Gemini slowly, and try again if a call fails."""
    time.sleep(PAUSE_SECONDS)
    for _ in range(MAX_TRIES - 1):
        try:
            return ask_gemini(prompt)
        except RuntimeError as error:
            reason = str(error)[:80]
            print(f"  ({reason}... trying again in {RETRY_SECONDS} s)", flush=True)
            time.sleep(RETRY_SECONDS)
    return ask_gemini(prompt)


def missing_words(answer: str, expected: list[str]) -> list[str]:
    """Return the expected words or numbers that the answer does not mention."""
    text = re.sub(r"\[[\d,\s]+\]", " ", answer)  # citations are not part of the answer
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 4,000 becomes 4000
    return [
        word
        for word in expected
        # Not inside a longer word or number: 8 must not match 18 or 8.4.
        if not re.search(
            rf"(?<![\w.]){re.escape(word)}(?!\w|\.\d)", text, re.IGNORECASE
        )
    ]


def evaluate(path: str, question_set: str) -> None:
    """Ask every question once, print each answer, then a summary."""
    records = build_records(path)
    questions = [("broad", question, []) for question in BROAD]
    questions += [
        ("specific", item["question"], item["answer_mentions"])
        for item in SPECIFIC[question_set]
    ]
    questions += [("off-topic", question, []) for question in OFF_TOPIC]
    questions += [("off-topic", question, []) for question in MORE_OFF_TOPIC]

    totals = {"broad": 0, "specific": 0, "off-topic": 0}
    good = {"broad": 0, "specific": 0, "off-topic": 0}
    answered = uncited = errors = 0

    for kind, question, expected in questions:
        results = search(question, records, TOP_K)
        try:
            reply = generate_answer(question, results, ask_with_pauses)
        except RuntimeError as error:
            errors += 1
            print(f"\nERROR    {kind} | {question}\n  {error}", flush=True)
            continue

        refused = reply["answer"] == NOT_FOUND_MESSAGE
        missing = [] if refused else missing_words(reply["answer"], expected)
        numbers = [source["number"] for source in reply["sources"]]
        if not refused:
            answered += 1
            uncited += not numbers

        totals[kind] += 1
        good[kind] += refused if kind == "off-topic" else not refused and not missing

        status = "REFUSED" if refused else "CHECK" if missing else "ANSWERED"
        print(f"\n{status:<8} {kind} | {results[0]['score']:.3f} | {question}")
        if missing:
            print(f"  does not mention: {missing}")
        if not refused:
            print(f"  sources {numbers}: {' '.join(reply['answer'].split())}")
        sys.stdout.flush()  # show each answer now, also when saving to a file

    print("\n--- Summary (read the answers too: these are only counts) ---")
    print(f"Broad answered          : {good['broad']}/{totals['broad']}")
    print(f"Specific, words found   : {good['specific']}/{totals['specific']}")
    print(f"Off-topic refused       : {good['off-topic']}/{totals['off-topic']}")
    print(f"Answers citing nothing  : {uncited}/{answered}")
    print(f"Failed calls, not counted: {errors}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print Gemini's final answers to the evaluation questions"
    )
    parser.add_argument("pdf", help="path to the pdf (excerpts are sent to Google)")
    parser.add_argument(
        "--questions",
        choices=SPECIFIC,
        default="transformer",
        help="which specific questions fit this pdf",
    )
    args = parser.parse_args()

    # When saving to a file, Windows may not know every character in an answer.
    sys.stdout.reconfigure(errors="replace")
    evaluate(args.pdf, args.questions)


if __name__ == "__main__":
    main()
