from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from reliab.dataset import EvalItem, load_items

DATA_PATH = Path(__file__).parent.parent / "data" / "eval" / "qa_v0.csv"


def test_eval_item_stores_reference() -> None:
    item = EvalItem(1, "What's the capital of India?", "New Delhi")
    assert item.reference == "New Delhi"


def test_eval_item_is_frozen() -> None:
    item = EvalItem(2, "What's the Region around India's Capital called?", "NCR")
    with pytest.raises(FrozenInstanceError):
        item.reference = "Mumbai"


def test_load_items_returns_ten_items() -> None:
    items = load_items(DATA_PATH)
    assert len(items) == 10


def test_load_items_strips_whitespace() -> None:
    items = load_items(DATA_PATH)
    assert items[0].reference == "New Delhi"

def test_load_items_rejects_empty_answer(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.csv"
    bad_file.write_text("S.no,Question,Answer\n1, what is 2+2?,\n", encoding = "utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_items(bad_file)

def test_load_items_last_item_has_id_ten() -> None:
    items = load_items(DATA_PATH)
    assert items[-1].item_id == 10

def test_load_results_returns_ten_items() -> None:
    results_path = Path(__file__).parent.parent / "data" / "runs" / "run_001.jsonl"
    from reliab.runner import load_results
    results = load_results(results_path)
    assert len(results) == 10
    assert results[0].item_id == 1