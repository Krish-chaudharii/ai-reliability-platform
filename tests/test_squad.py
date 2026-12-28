import csv
import json

import pytest

from reliab.dataset import load_passage_items
from reliab.squad import (
    sample_extension,
    sample_pilot,
    write_extension_csv,
    write_pilot_csv,
)


def _write_squad(path):
    articles = []
    for index, impossible in enumerate([False, True, False, True, False, True]):
        answer = {"text": f"answer-{index}"}
        articles.append({
            "title": f"Title {index}",
            "paragraphs": [{
                "context": f"Context {index} has useful facts.",
                "qas": [
                    {
                        "id": f"q{index:02}",
                        "question": f"Question {index}?",
                        "is_impossible": impossible,
                        "answers": [] if impossible else [answer, answer, {"text": f"alt-{index}"}],
                    },
                    {
                        "id": f"q{index:02}-second",
                        "question": f"Second question {index}?",
                        "is_impossible": impossible,
                        "answers": [] if impossible else [answer],
                    },
                ],
            }],
        })
    path.write_text(json.dumps({"data": articles}), encoding="utf-8")


def test_sample_pilot_is_deterministic_and_one_per_paragraph(tmp_path):
    source = tmp_path / "tiny.json"
    _write_squad(source)

    first = sample_pilot(source, 3, 3, 42)
    second = sample_pilot(source, 3, 3, 42)

    assert first == second
    assert len(first) == 6
    assert sum(row["answerable"] for row in first) == 3
    assert sum(not row["answerable"] for row in first) == 3
    assert len({(row["article_index"], row["paragraph_index"]) for row in first}) == 6


def test_sample_pilot_samples_both_kinds_from_mixed_paragraphs(tmp_path):
    source = tmp_path / "mixed.json"
    paragraphs = []
    for index in range(8):
        paragraphs.append({
            "context": f"Context {index}.",
            "qas": [
                {
                    "id": f"56{index:02}",
                    "question": f"Answerable question {index}?",
                    "is_impossible": False,
                    "answers": [{"text": f"answer-{index}"}],
                },
                {
                    "id": f"5a{index:02}",
                    "question": f"Unanswerable question {index}?",
                    "is_impossible": True,
                    "answers": [],
                },
            ],
        })
    source.write_text(
        json.dumps({"data": [{"title": "Mixed", "paragraphs": paragraphs}]}),
        encoding="utf-8",
    )

    first = sample_pilot(source, 3, 3, 42)
    second = sample_pilot(source, 3, 3, 42)

    assert first == second
    assert sum(row["answerable"] for row in first) == 3
    assert sum(not row["answerable"] for row in first) == 3
    keys = [(row["article_index"], row["paragraph_index"]) for row in first]
    assert len(set(keys)) == len(keys)


def test_sample_pilot_rejects_too_few_candidates(tmp_path):
    source = tmp_path / "tiny.json"
    _write_squad(source)

    with pytest.raises(ValueError):
        sample_pilot(source, 4, 3, 42)


def test_csv_round_trip_preserves_passage_fields(tmp_path):
    source = tmp_path / "tiny.json"
    output = tmp_path / "pilot.csv"
    _write_squad(source)
    rows = sample_pilot(source, 3, 3, 42)

    write_pilot_csv(rows, output)
    items = load_passage_items(output)

    assert len(items) == 6
    assert items[0].context
    assert items[0].question
    with output.open(encoding="utf-8", newline="") as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == [
        "item_id", "source_id", "title", "question", "context", "reference",
        "alt_references", "answerable",
    ]
    source_by_id = {row["source_id"]: row for row in rows}
    for item, row in zip(items, written):
        expected = source_by_id[row["source_id"]]
        assert item.item_id == int(row["item_id"])
        assert item.question == expected["question"]
        assert item.context == expected["context"]
        assert item.reference == expected["reference"]
        assert item.answerable is expected["answerable"]


def test_load_passage_items_reference_validation(tmp_path):
    path = tmp_path / "rows.csv"
    fields = [
        "item_id", "source_id", "title", "question", "context", "reference",
        "alt_references", "answerable",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "item_id": 1, "source_id": "a", "title": "T", "question": "Q?",
            "context": "C", "reference": "", "alt_references": "", "answerable": "false",
        })
    assert load_passage_items(path)[0].reference == ""

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "item_id": 1, "source_id": "a", "title": "T", "question": "Q?",
            "context": "C", "reference": "", "alt_references": "", "answerable": "true",
        })
    with pytest.raises(ValueError, match="line 2"):
        load_passage_items(path)


def test_sample_extension_filters_contexts_and_is_deterministic(tmp_path):
    source = tmp_path / "tiny.json"
    _write_squad(source)
    excluded = {"Context 0 has useful facts.", "Context 3 has useful facts."}

    first = sample_extension(source, excluded, 2, 2, 17)
    second = sample_extension(source, excluded, 2, 2, 17)

    assert first == second
    assert len(first) == 4
    assert sum(row["answerable"] for row in first) == 2
    assert sum(not row["answerable"] for row in first) == 2
    assert not any(row["context"] in excluded for row in first)
    keys = [(row["article_index"], row["paragraph_index"]) for row in first]
    assert len(set(keys)) == len(keys)


def test_sample_extension_rejects_too_few_remaining_candidates(tmp_path):
    source = tmp_path / "tiny.json"
    _write_squad(source)

    with pytest.raises(ValueError, match="Not enough answerable paragraphs"):
        sample_extension(source, {"Context 0 has useful facts."}, 3, 2, 17)


def test_write_extension_csv_starts_at_id_and_round_trips(tmp_path):
    source = tmp_path / "tiny.json"
    output = tmp_path / "extension.csv"
    _write_squad(source)
    rows = sample_extension(source, set(), 2, 2, 17)

    write_extension_csv(rows, output, 61)
    items = load_passage_items(output)

    assert [item.item_id for item in items] == [61, 62, 63, 64]
    with output.open(encoding="utf-8", newline="") as f:
        written = list(csv.DictReader(f))
    assert [row["source_id"] for row in written] == sorted(
        row["source_id"] for row in rows
    )


def test_write_extension_csv_refuses_existing_path(tmp_path):
    output = tmp_path / "extension.csv"
    output.write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_extension_csv([], output, 61)

    assert output.read_text(encoding="utf-8") == "keep me"
