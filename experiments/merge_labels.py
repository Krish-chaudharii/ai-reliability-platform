import argparse
import csv
from pathlib import Path

from reliab.autolabel import merge_labels
from reliab.runner import load_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="pilot_run_001")
    parser.add_argument("--run-file", default="data/runs/pilot_run_001.jsonl")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    auto_path = root / "data/labels" / f"{args.prefix}_auto.csv"
    human_path = root / "data/labels" / f"{args.prefix}_human.csv"
    output_path = root / "data/labels" / f"{args.prefix}_final.csv"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    with open(auto_path, encoding="utf-8-sig", newline="") as f:
        auto_rows = list(csv.DictReader(f))
    with open(human_path, encoding="utf-8-sig", newline="") as f:
        human_rows = list(csv.DictReader(f))
    merged, report = merge_labels(auto_rows, human_rows)
    answerable_by_id = {
        result.item_id: result.answerable for result in load_results(root / args.run_file)
    }
    auto_by_id = {int(row["item_id"]): row for row in auto_rows}
    human_audits = [
        row
        for row in human_rows
        if int(row["item_id"]) in auto_by_id and auto_by_id[int(row["item_id"])].get("status") == "auto"
    ]
    agreement_by_group: dict[bool, tuple[int, int]] = {}
    for answerable in (True, False):
        rows = [row for row in human_audits if answerable_by_id.get(int(row["item_id"])) is answerable]
        agreed = sum(
            str(auto_by_id[int(row["item_id"])].get("label", "")).strip() == str(row["label"]).strip()
            for row in rows
        )
        agreement_by_group[answerable] = (agreed, len(rows))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "label", "note", "source"])
        writer.writeheader()
        writer.writerows(merged)
    print(f"Report: {report}")
    print(f"Audit agreement: {report['n_audit_agree']} of {report['n_audit']}")
    answerable_agreed, answerable_total = agreement_by_group[True]
    unanswerable_agreed, unanswerable_total = agreement_by_group[False]
    print(f"Audit agreement (answerable items): {answerable_agreed} of {answerable_total}")
    print(f"Audit agreement (unanswerable items): {unanswerable_agreed} of {unanswerable_total}")
    print(f"Wrote {output_path}")
