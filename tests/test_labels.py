from pathlib import Path
import pytest
from reliab.labels import load_final_labels, load_labels

LABELS_PATH = Path(__file__).parent.parent / "data" / "labels"/ "run_001_labels.csv"

def test_load_labels_return_ten_labels() -> None:
    labels = load_labels(LABELS_PATH)
    assert len(labels) == 10

def test_load_labels_rejects_invalid_label(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_labels.csv"
    bad_file.write_text("item_id,label,note\n1,maybe,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid label"):
        load_labels(bad_file)

def test_load_final_labels_accepts_valid_file(tmp_path: Path) -> None:
    path = tmp_path / "final.csv"
    path.write_text("item_id,label,note,source\n1,correct,ok,human\n", encoding="utf-8")
    labels = load_final_labels(path)
    assert labels[1].label == "correct"
    assert labels[1].source == "human"


@pytest.mark.parametrize("row,field", [("1,maybe,,auto", "label"), ("1,correct,,other", "source")])
def test_load_final_labels_rejects_bad_values(tmp_path: Path, row: str, field: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(f"item_id,label,note,source\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_final_labels(path)

