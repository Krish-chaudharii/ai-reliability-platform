from pathlib import Path
import pytest
from reliab.labels import load_labels

LABELS_PATH = Path(__file__).parent.parent / "data" / "labels"/ "run_001_labels.csv"

def test_load_labels_return_ten_labels() -> None:
    labels = load_labels(LABELS_PATH)
    assert len(labels) == 10

def test_load_labels_rejects_invalid_label(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_labels.csv"
    bad_file.write_text("item_id,label,note\n1,maybe,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid label"):
        load_labels(bad_file)
        