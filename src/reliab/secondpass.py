from collections import Counter

from reliab.autolabel import abstention_kind
from reliab.labels import VALID_LABELS


def select_second_pass_ids(
    final_rows: list[dict], answerable_by_id: dict[int, bool]
) -> list[int]:
    seen: set[int] = set()
    selected: list[int] = []
    for row in final_rows:
        item_id = int(row["item_id"])
        if item_id in seen:
            raise ValueError(f"Duplicate item_id {item_id} in final rows")
        seen.add(item_id)
        if item_id not in answerable_by_id:
            raise ValueError(f"Missing answerable flag for item {item_id}")
        if row.get("source") == "auto" and answerable_by_id[item_id] is False:
            selected.append(item_id)
    return sorted(selected)


def behavior(answer: str) -> str:
    return "abstained" if abstention_kind(answer) != "none" else "answered"


def merge_second_pass(
    first_rows: list[dict],
    second_rows: list[dict],
    behavior_by_id: dict[int, str],
) -> tuple[list[dict], dict]:
    first_by_id: dict[int, dict] = {}
    second_by_id: dict[int, dict] = {}
    for rows, target, name in (
        (first_rows, first_by_id, "first-pass"),
        (second_rows, second_by_id, "second-pass"),
    ):
        for row in rows:
            item_id = int(row["item_id"])
            if item_id in target:
                raise ValueError(f"Duplicate item_id {item_id} in {name} rows")
            target[item_id] = row

    for item_id, row in first_by_id.items():
        label = str(row.get("label", "")).strip()
        if not label or label not in VALID_LABELS:
            raise ValueError(f"Item {item_id}: invalid or empty first-pass label '{label}'")
    for item_id, row in second_by_id.items():
        label = str(row.get("label", "")).strip()
        if not label or label not in VALID_LABELS:
            raise ValueError(f"Item {item_id}: invalid or empty second-pass label '{label}'")
        first = first_by_id.get(item_id)
        if first is None:
            raise ValueError(f"Second-pass item {item_id} is not in first-pass rows")
        if first.get("source") != "auto":
            raise ValueError(f"Second-pass item {item_id} does not have auto source")
        if item_id not in behavior_by_id or behavior_by_id[item_id] not in {
            "abstained", "answered"
        }:
            raise ValueError(f"Missing or invalid behavior for item {item_id}")

    merged: list[dict] = []
    agreements = {"abstained": {"n": 0, "agree": 0}, "answered": {"n": 0, "agree": 0}}
    n_agree = 0
    for item_id in sorted(first_by_id):
        first = first_by_id[item_id]
        second = second_by_id.get(item_id)
        if second is None:
            merged.append({
                "item_id": item_id,
                "label": first["label"],
                "note": first["note"],
                "source": first["source"],
                "first_pass_label": "",
            })
            continue
        first_label = str(first["label"]).strip()
        second_label = str(second["label"]).strip()
        agreed = first_label == second_label
        n_agree += int(agreed)
        group = agreements[behavior_by_id[item_id]]
        group["n"] += 1
        group["agree"] += int(agreed)
        merged.append({
            "item_id": item_id,
            "label": second_label,
            "note": str(second.get("note", "")).strip(),
            "source": "human",
            "first_pass_label": first_label,
        })

    report = {
        "n_total": len(merged),
        "n_second_pass": len(second_by_id),
        "n_agree": n_agree,
        "agreement_by_behavior": agreements,
        "label_counts": dict(sorted(Counter(row["label"] for row in merged).items())),
    }
    return merged, report
