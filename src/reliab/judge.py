from reliab.labels import VALID_LABELS
from reliab.llm import ask_model
from reliab.cache import ResponseCache, cached_ask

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
    cache: ResponseCache | None = None,
) -> str:
    prompt = JUDGE_PROMPT.format(
        question=question, reference=reference, answer=answer
    )
    if cache is None:
        reply = ask_model(prompt, model=model)
    else:
        reply = cached_ask(prompt, model=model, cache=cache)
    return parse_judge_reply(reply)
