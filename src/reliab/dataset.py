import csv
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class EvalItem:
    item_id: int
    question: str
    reference: str
    context: str = ""
    answerable: bool = True

def load_items(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):
            question = row["Question"].strip()
            reference = row["Answer"].strip()
            if not question or not reference:
                raise ValueError(
                    f"Row on line {line_number} has an empty question or answer"
                )
            item = EvalItem(
                item_id = int(row["S.no"]),
                question = question,
                reference = reference,
            )
            items.append(item)
    return items


def load_passage_items(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):
            question = row["question"].strip()
            context = row["context"].strip()
            reference = row["reference"].strip()
            answerable = row["answerable"].strip().lower() == "true"
            if not question or not context:
                raise ValueError(f"Row on line {line_number} has an empty question or context")
            if answerable and not reference:
                raise ValueError(f"Row on line {line_number} has an empty reference")
            items.append(EvalItem(
                item_id=int(row["item_id"]),
                question=question,
                reference=reference,
                context=context,
                answerable=answerable,
            ))
    return items
