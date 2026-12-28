import csv
import json
import random
from pathlib import Path


def read_squad(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        document = json.load(f)

    records: list[dict] = []
    for article_index, article in enumerate(document["data"]):
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                records.append({
                    "source_id": qa["id"],
                    "title": article["title"],
                    "question": qa["question"],
                    "context": paragraph["context"],
                    "is_impossible": bool(qa["is_impossible"]),
                    "answers": [answer["text"] for answer in qa["answers"]],
                    "paragraph_index": paragraph_index,
                    "article_index": article_index,
                })
    return records


def sample_pilot(
    path: Path, n_answerable: int, n_unanswerable: int, seed: int
) -> list[dict]:
    return _sample_squad(path, n_answerable, n_unanswerable, seed, set())


def sample_extension(
    path: Path,
    exclude_contexts: set[str],
    n_answerable: int,
    n_unanswerable: int,
    seed: int,
) -> list[dict]:
    return _sample_squad(path, n_answerable, n_unanswerable, seed, exclude_contexts)


def _sample_squad(
    path: Path,
    n_answerable: int,
    n_unanswerable: int,
    seed: int,
    exclude_contexts: set[str],
) -> list[dict]:
    paragraphs: dict[tuple[int, int], dict[str, list[dict]]] = {}
    for row in read_squad(path):
        if row["context"] in exclude_contexts:
            continue
        paragraph_key = (row["article_index"], row["paragraph_index"])
        group = paragraphs.setdefault(paragraph_key, {"answerable": [], "unanswerable": []})
        kind = "unanswerable" if row["is_impossible"] else "answerable"
        group[kind].append(row)
    for group in paragraphs.values():
        group["answerable"].sort(key=lambda row: row["source_id"])
        group["unanswerable"].sort(key=lambda row: row["source_id"])

    answerable_pool = sorted(
        key for key, group in paragraphs.items() if group["answerable"]
    )
    if len(answerable_pool) < n_answerable:
        raise ValueError("Not enough answerable paragraphs for requested sample")

    rng = random.Random(seed)
    chosen_answerable = rng.sample(answerable_pool, n_answerable)
    selected = [
        rng.choice(paragraphs[key]["answerable"]) for key in chosen_answerable
    ]

    chosen_answerable_set = set(chosen_answerable)
    unanswerable_pool = sorted(
        key for key, group in paragraphs.items()
        if group["unanswerable"] and key not in chosen_answerable_set
    )
    if len(unanswerable_pool) < n_unanswerable:
        raise ValueError("Not enough unanswerable paragraphs for requested sample")
    chosen_unanswerable = rng.sample(unanswerable_pool, n_unanswerable)
    selected.extend(
        rng.choice(paragraphs[key]["unanswerable"]) for key in chosen_unanswerable
    )
    for row in selected:
        answers = list(dict.fromkeys(row["answers"]))
        row["reference"] = answers[0] if answers else ""
        row["alt_references"] = " | ".join(answers)
        row["answerable"] = not row["is_impossible"]
    return sorted(selected, key=lambda row: row["source_id"])


def write_extension_csv(rows: list[dict], path: Path, start_id: int) -> None:
    fields = [
        "item_id", "source_id", "title", "question", "context",
        "reference", "alt_references", "answerable",
    ]
    with open(path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item_id, row in enumerate(
            sorted(rows, key=lambda item: item["source_id"]), start=start_id
        ):
            writer.writerow({
                "item_id": item_id,
                "source_id": row["source_id"],
                "title": row["title"],
                "question": row["question"],
                "context": row["context"],
                "reference": row["reference"],
                "alt_references": row["alt_references"],
                "answerable": "true" if row["answerable"] else "false",
            })


def write_pilot_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "item_id", "source_id", "title", "question", "context",
        "reference", "alt_references", "answerable",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item_id, row in enumerate(sorted(rows, key=lambda item: item["source_id"]), start=1):
            writer.writerow({
                "item_id": item_id,
                "source_id": row["source_id"],
                "title": row["title"],
                "question": row["question"],
                "context": row["context"],
                "reference": row["reference"],
                "alt_references": row["alt_references"],
                "answerable": "true" if row["answerable"] else "false",
            })
