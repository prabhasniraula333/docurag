import pytest

from scripts import evaluate_answers
from scripts.evaluate_answers import ask_with_pauses, missing_words


@pytest.fixture
def pauses(monkeypatch):
    """Replace time.sleep, so the tests do not wait; return the requested pauses."""
    seconds = []
    monkeypatch.setattr(evaluate_answers.time, "sleep", seconds.append)
    return seconds


def test_missing_words_reports_what_the_answer_leaves_out():
    assert missing_words("They used P100 GPUs [2].", ["8", "P100"]) == ["8"]


def test_citation_numbers_do_not_count_as_part_of_the_answer():
    assert missing_words("They used P100 GPUs [8].", ["8"]) == ["8"]


def test_a_number_must_match_completely():
    assert missing_words("It took 18 days and scored 28.4.", ["8", "28"]) == ["8", "28"]
    assert missing_words("N = 6 layers, 28.4.", ["6", "28.4"]) == []


def test_capitals_and_thousands_commas_do_not_matter():
    assert missing_words("The adam optimizer, 4,000 steps", ["Adam", "4000"]) == []


def test_every_call_waits_first_to_stay_under_the_limit(monkeypatch, pauses):
    monkeypatch.setattr(evaluate_answers, "ask_gemini", lambda prompt: "ok")

    assert ask_with_pauses("hi") == "ok"
    assert pauses == [evaluate_answers.PAUSE_SECONDS]


def test_a_failed_call_is_tried_again_after_a_longer_pause(monkeypatch, pauses):
    replies = [RuntimeError("429"), "ok"]

    def ask_gemini(prompt):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(evaluate_answers, "ask_gemini", ask_gemini)

    assert ask_with_pauses("hi") == "ok"
    assert pauses == [
        evaluate_answers.PAUSE_SECONDS,
        evaluate_answers.RETRY_SECONDS,
    ]


def test_a_call_that_keeps_failing_raises_the_error(monkeypatch, pauses):
    def always_fails(prompt):
        raise RuntimeError("503")

    monkeypatch.setattr(evaluate_answers, "ask_gemini", always_fails)

    with pytest.raises(RuntimeError, match="503"):
        ask_with_pauses("hi")
