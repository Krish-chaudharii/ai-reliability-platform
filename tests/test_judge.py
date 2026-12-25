import pytest

from reliab.judge import parse_judge_reply


def test_parse_judge_reply_cleans_formatting() -> None:
    assert parse_judge_reply("**Partly_correct**.\n") == "partly_correct"


def test_parse_judge_reply_rejects_unexpected_text() -> None:
    with pytest.raises(ValueError, match="unexpected judge reply"):
        parse_judge_reply("The answer seems fine to me")