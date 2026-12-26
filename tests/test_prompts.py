from reliab.dataset import EvalItem
from reliab.prompts import ABSTAIN_PHRASE, build_passage_prompt


def test_passage_prompt_contains_context_question_and_abstain_phrase():
    item = EvalItem(1, "Who wrote it?", "Ada", "Ada wrote the report.")

    prompt = build_passage_prompt(item)

    assert item.context in prompt
    assert item.question in prompt
    assert ABSTAIN_PHRASE in prompt
