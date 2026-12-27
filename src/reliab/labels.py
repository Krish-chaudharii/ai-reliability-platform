import csv
from dataclasses import dataclass
from pathlib import Path

VALID_LABELS = {"correct", "partly_correct", "incorrect", "cannot_judge"}

@dataclass(frozen=True)
class HumanLabel:
    item_id: int
    label: str
    note: str

@dataclass(frozen=True)
class FinalLabel:
    item_id: int
    label: str
    note: str
    source: str

def load_labels(path: Path) -> dict[int, HumanLabel]:
    labels: dict[int, HumanLabel] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):
            label = row["label"].strip()
            if label not in VALID_LABELS:
                raise ValueError(f"Line {line_number}: invalid label '{label}'")
            item_id = int(row["item_id"])
            labels[item_id] = HumanLabel(
                item_id=item_id,
                label=label,
                note=row["note"].strip(),
            )
    return labels

def load_final_labels(path: Path) -> dict[int, FinalLabel]:
    labels: dict[int, FinalLabel] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):
            label = row["label"].strip()
            source = row["source"].strip()
            if label not in VALID_LABELS:
                raise ValueError(f"Line {line_number}: invalid label '{label}'")
            if source not in {"auto", "human"}:
                raise ValueError(f"Line {line_number}: invalid source '{source}'")
            item_id = int(row["item_id"])
            labels[item_id] = FinalLabel(item_id, label, row["note"].strip(), source)
    return labels
