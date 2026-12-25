from reliab.labels import VALID_LABELS
from reliab.llm import ask_model

JUDGE_PROMPT = """You are grading an answer to a question.

Question: {question}
Reference answer (may be short or incomplete): {reference}
Model answer: {answer}

Decide whether the model answer is true. Reply with exactly one word:
correct, partly_correct, incorrect, or cannot_judge."""


def parse_judge_reply(reply: str) -> str:
    label = reply.strip().strip("*`. \n").lower()
    if label not in VALID_LABELS:
        raise ValueError(f"unexpected judge reply: {reply!r}")
    return label


def judge_answer(
    question: str,
    reference: str,
    answer: str,
    model: str = "gemini-3.1-flash-lite",
) -> str:
    prompt = JUDGE_PROMPT.format(
        question=question, reference=reference, answer=answer
    )
    return parse_judge_reply(ask_model(prompt, model=model))