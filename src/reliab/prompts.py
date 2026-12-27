import re
from dataclasses import replace

from reliab.dataset import EvalItem

ABSTAIN_PHRASE = "NOT ANSWERABLE FROM PASSAGE"

_PROMPT_TEMPLATE = (
    "Answer the question using only the passage below. Reply with a short "
    "answer (one sentence at most). If the passage does not contain the "
    f"answer, reply with exactly: {ABSTAIN_PHRASE}\n\n"
    "Passage:\n{context}\n\n"
    "Question: {question}"
)


def build_passage_prompt(item: EvalItem) -> str:
    return _PROMPT_TEMPLATE.format(context=item.context, question=item.question)


def build_passage_prompt_no_abstain(item: EvalItem) -> str:
    return _PROMPT_TEMPLATE.format(context=item.context, question=item.question).replace(
        f" If the passage does not contain the answer, reply with exactly: {ABSTAIN_PHRASE}",
        "",
    )


def truncate_to_first_half(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[: max(1, len(sentences) // 2)])


def build_passage_prompt_half(item: EvalItem) -> str:
    return build_passage_prompt(replace(item, context=truncate_to_first_half(item.context)))


PROMPT_VARIANTS = {
    "base": build_passage_prompt,
    "no_abstain": build_passage_prompt_no_abstain,
    "half_passage": build_passage_prompt_half,
}
