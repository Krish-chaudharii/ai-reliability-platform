import csv
from pathlib import Path

from reliab.autolabel import merge_labels


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    auto_path = root / "data/labels/pilot_run_001_auto.csv"
    human_path = root / "data/labels/pilot_run_001_human.csv"
    output_path = root / "data/labels/pilot_run_001_final.csv"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    with open(auto_path, encoding="utf-8-sig", newline="") as f:
        auto_rows = list(csv.DictReader(f))
    with open(human_path, encoding="utf-8-sig", newline="") as f:
        human_rows = list(csv.DictReader(f))
    merged, report = merge_labels(auto_rows, human_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "label", "note", "source"])
        writer.writeheader()
        writer.writerows(merged)
    print(f"Report: {report}")
    print(f"Audit agreement: {report['n_audit_agree']} of {report['n_audit']}")
    print(f"Wrote {output_path}")
