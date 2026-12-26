import random

from reliab.runner import RunResult


def shuffled_order(items: list[RunResult], seed: int) -> list[RunResult]:
    result = list(items)
    random.Random(seed).shuffle(result)
    return result


def build_review_markdown(
    items: list[RunResult], alt_references: dict[int, str] | None = None
) -> str:
    sections = ["# Human review queue"]
    for item in items:
        sections.extend([
            f"## Item {item.item_id}",
            f"**Question:** {item.question}",
            f"**Passage:** {item.context}",
            f"**Model answer:** {item.answer}",
        ])
        alternatives = (alt_references or {}).get(item.item_id, "").strip()
        if alternatives:
            sections.append(f"**All accepted answers:** {alternatives}")
        sections.append("**Label:**\n\n**Note:**")
    return "\n\n".join(sections) + "\n"
