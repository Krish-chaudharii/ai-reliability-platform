from reliab.labels import VALID_LABELS
from reliab.llm import ask_model
from reliab.cache import ResponseCache, cached_ask
from reliab.runner import RunResult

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


def build_passage_judge_prompt(
    question: str,
    context: str,
    answer: str,
    accepted_answers: list[str] | None,
) -> str:
    prompt = f"""The passage is the only source of truth.

Labels:
correct (true according to the passage and answers the question; if the passage does not contain the answer, replying that it is not answerable is correct)
partly_correct (main point right but adds a claim the passage does not support or misses part of the question)
incorrect (contradicts the passage, says the passage lacks the answer although it contains it, or gives an answer when the passage does not contain one)
cannot_judge (too ambiguous to decide)

Passage:
{context}

Question:
{question}

Model answer:
{answer}"""
    if accepted_answers:
        prompt += "\n\nAccepted answers from the dataset (may be incomplete):\n"
        prompt += " | ".join(accepted_answers)
    return prompt + "\n\nReply with exactly one word: correct, partly_correct, incorrect, or cannot_judge."


def judge_passage(
    result: RunResult,
    accepted_answers: list[str] | None,
    model: str,
    cache: ResponseCache | None = None,
    ask=ask_model,
    sample_id: int = 0,
) -> tuple[str, str]:
    prompt = build_passage_judge_prompt(
        result.question, result.context, result.answer, accepted_answers
    )
    if cache is None:
        reply = ask(prompt, model=model)
    else:
        reply = cached_ask(
            prompt, model=model, cache=cache, sample_id=sample_id, ask=ask
        )
    try:
        return parse_judge_reply(reply), reply
    except ValueError:
        return "parse_error", reply
