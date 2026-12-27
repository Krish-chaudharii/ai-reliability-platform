from reliab.dataset import EvalItem
from reliab.prompts import (
    ABSTAIN_PHRASE,
    build_passage_prompt,
    build_passage_prompt_half,
    build_passage_prompt_no_abstain,
    truncate_to_first_half,
)


def test_passage_prompt_contains_context_question_and_abstain_phrase():
    item = EvalItem(1, "Who wrote it?", "Ada", "Ada wrote the report.")

    prompt = build_passage_prompt(item)

    assert item.context in prompt
    assert item.question in prompt
    assert ABSTAIN_PHRASE in prompt


def test_base_prompt_text_is_unchanged():
    item = EvalItem(1, "Who wrote it?", "Ada", "Ada wrote the report.")

    assert build_passage_prompt(item) == (
        "Answer the question using only the passage below. Reply with a short "
        "answer (one sentence at most). If the passage does not contain the "
        "answer, reply with exactly: NOT ANSWERABLE FROM PASSAGE\n\n"
        "Passage:\nAda wrote the report.\n\nQuestion: Who wrote it?"
    )


def test_no_abstain_prompt_keeps_passage_and_question():
    item = EvalItem(1, "Who wrote it?", "Ada", "Ada wrote the report.")

    prompt = build_passage_prompt_no_abstain(item)

    assert ABSTAIN_PHRASE not in prompt
    assert "Passage:\nAda wrote the report." in prompt
    assert "Question: Who wrote it?" in prompt


def test_half_prompt_uses_first_half_of_passage():
    item = EvalItem(1, "What happened?", "One", "First. Second! Third? Fourth.")

    prompt = build_passage_prompt_half(item)

    assert "First. Second!" in prompt
    assert "Third?" not in prompt
    assert "Fourth." not in prompt


def test_truncate_to_first_half_sentence_counts():
    assert truncate_to_first_half("One.") == "One."
    assert truncate_to_first_half("One. Two.") == "One."
    assert truncate_to_first_half("One. Two. Three. Four. Five.") == "One. Two."
