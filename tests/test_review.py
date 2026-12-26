from reliab.review import build_review_markdown
from reliab.runner import RunResult


def test_review_markdown_includes_all_accepted_answers() -> None:
    item = RunResult(1, "Question?", "gold", "Answer", "model", context="Passage")
    markdown = build_review_markdown([item], {1: "gold | accepted form"})
    assert "**All accepted answers:** gold | accepted form" in markdown
