from reliab.scoring import contains_match, normalize


def test_normalize_removes_markdown_and_case() -> None:
    assert normalize("The capital is **New Delhi**.") == "the capital is new delhi"


def test_contains_match_finds_reference_in_sentence() -> None:
    assert contains_match("The capital of India is **New Delhi**.", "New Delhi")

def test_contains_match_respects_whole_words() -> None:
    assert not contains_match("A big group of people", "UP")
    assert contains_match("The capital of India is New Delhi.", "New Delhi")