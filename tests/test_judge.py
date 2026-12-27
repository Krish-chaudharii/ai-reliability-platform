import pytest
from pathlib import Path

from reliab.cache import ResponseCache, make_key
from reliab.judge import build_passage_judge_prompt, judge_passage, parse_judge_reply
from reliab.runner import RunResult

RESULT = RunResult(1, "Question?", "ref", "Answer", "model", context="Passage text")


def test_parse_judge_reply_cleans_formatting() -> None:
    assert parse_judge_reply("**Partly_correct**.\n") == "partly_correct"


def test_parse_judge_reply_rejects_unexpected_text() -> None:
    with pytest.raises(ValueError, match="unexpected judge reply"):
        parse_judge_reply("The answer seems fine to me")


def test_passage_prompt_variants() -> None:
    blind = build_passage_judge_prompt("Q", "P", "A", None)
    reference = build_passage_judge_prompt("Q", "P", "A", ["secret answer"])
    assert "secret answer" not in blind
    assert "secret answer" in reference
    assert "answerable" in blind
    assert "marks the question answerable" not in blind.lower()
    assert "marks the question answerable" not in reference.lower()


def test_judge_passage_parses_and_handles_bad_reply(tmp_path: Path) -> None:
    assert judge_passage(RESULT, None, "fake", ask=lambda prompt, model: "correct")[0] == "correct"
    label, raw = judge_passage(RESULT, None, "fake", ask=lambda prompt, model: "maybe")
    assert (label, raw) == ("parse_error", "maybe")


def test_judge_passage_uses_cache(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite")
    calls = 0

    def fake_ask(prompt: str, model: str) -> str:
        nonlocal calls
        calls += 1
        return "incorrect"

    assert judge_passage(RESULT, None, "fake", cache, fake_ask)[0] == "incorrect"
    assert judge_passage(RESULT, None, "fake", cache, fake_ask)[0] == "incorrect"
    assert calls == 1


def test_judge_passage_sample_id_controls_cache_key(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite")
    prompt = build_passage_judge_prompt(RESULT.question, RESULT.context, RESULT.answer, None)
    assert make_key("fake", prompt, 0) == make_key("fake", prompt)
    calls = 0

    def fake_ask(prompt: str, model: str) -> str:
        nonlocal calls
        calls += 1
        return "correct"

    assert judge_passage(RESULT, None, "fake", cache, fake_ask)[0] == "correct"
    assert judge_passage(RESULT, None, "fake", cache, fake_ask, sample_id=0)[0] == "correct"
    assert calls == 1
    assert judge_passage(RESULT, None, "fake", cache, fake_ask, sample_id=1)[0] == "correct"
    assert calls == 2
