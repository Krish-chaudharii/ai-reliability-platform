from reliab.dataset import EvalItem

ABSTAIN_PHRASE = "NOT ANSWERABLE FROM PASSAGE"


def build_passage_prompt(item: EvalItem) -> str:
    return (
        "Answer the question using only the passage below. Reply with a short "
        "answer (one sentence at most). If the passage does not contain the "
        f"answer, reply with exactly: {ABSTAIN_PHRASE}\n\n"
        f"Passage:\n{item.context}\n\n"
        f"Question: {item.question}"
    )
