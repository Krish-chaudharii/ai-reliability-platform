import re


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def contains_match(answer: str, reference: str) -> bool:
    ref = normalize(reference)
    if not ref:
        return False
    return f" {ref} " in f" {normalize(answer)} "