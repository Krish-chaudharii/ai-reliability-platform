import csv
from pathlib import Path

from reliab.autolabel import auto_label, pick_audit_ids
from reliab.review import build_review_markdown, shuffled_order
from reliab.runner import load_results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = load_results(root / "data/runs/pilot_run_001.jsonl")
    references: dict[int, list[str]] = {}
    with open(root / "data/eval/squad_pilot_v1.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            alternatives = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            references[int(row["item_id"])] = alternatives or [row["reference"].strip()]

    auto_rows: list[dict[str, str | int]] = []
    review_candidates = []
    auto_ids: list[int] = []
    correct_count = 0
    incorrect_count = 0
    needs_human_count = 0
    for result in results:
        label, reason = auto_label(
            result.answer,
            result.answerable,
            references.get(result.item_id, [result.reference]),
        )
        status = "auto" if label is not None else "needs_human"
        auto_rows.append({"item_id": result.item_id, "label": label or "", "note": reason, "status": status})
        if label is None:
            needs_human_count += 1
            review_candidates.append(result)
        else:
            auto_ids.append(result.item_id)
            correct_count += label == "correct"
            incorrect_count += label == "incorrect"

    audit_ids = set(pick_audit_ids(auto_ids, 6, seed=11))
    by_id = {result.item_id: result for result in results}
    review_candidates.extend(by_id[item_id] for item_id in sorted(audit_ids))
    queue = shuffled_order(review_candidates, seed=7)

    auto_path = root / "data/labels/pilot_run_001_auto.csv"
    human_path = root / "data/labels/pilot_run_001_human.csv"
    review_path = root / "data/review/pilot_run_001_human_review.md"
    for path in (auto_path, human_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    auto_path.parent.mkdir(parents=True, exist_ok=True)
    human_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)

    with open(auto_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "label", "note", "status"])
        writer.writeheader()
        writer.writerows(auto_rows)
    with open(human_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "label", "note"])
        writer.writeheader()
        writer.writerows({"item_id": item.item_id, "label": "", "note": ""} for item in queue)
    alternatives_by_id: dict[int, str] = {}
    with open(root / "data/eval/squad_pilot_v1.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            values = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            alternatives_by_id[int(row["item_id"])] = " | ".join(values or [row["reference"].strip()])
    review_path.write_text(build_review_markdown(queue, alternatives_by_id), encoding="utf-8")

    print(f"Auto-labelled: {correct_count + incorrect_count} ({correct_count} correct, {incorrect_count} incorrect)")
    print(f"Need a human: {needs_human_count}")
    print(f"Audit size: {len(audit_ids)}")
    print(f"Total items for the human: {len(queue)}")
    print(f"Paths: {auto_path}, {human_path}, {review_path}")
