if __name__ == "__main__":
    import csv
    from pathlib import Path

    from reliab.runner import load_results
    from reliab.secondpass import behavior, merge_second_pass

    root = Path(__file__).resolve().parents[1]
    batches = (
        ("data/runs/pilot_run_001.jsonl", "data/labels/pilot_run_001_final.csv"),
        ("data/runs/pilot_var_ext_base.jsonl", "data/labels/ext_001_final.csv"),
    )
    first_rows = []
    answer_by_id: dict[int, str] = {}
    result_ids: set[int] = set()
    for run_file, labels_file in batches:
        results = load_results(root / run_file)
        for result in results:
            if result.item_id in result_ids:
                raise ValueError(f"The two runs share item id {result.item_id}")
            result_ids.add(result.item_id)
            answer_by_id[result.item_id] = behavior(result.answer)
        with open(root / labels_file, encoding="utf-8-sig", newline="") as handle:
            first_rows.extend(
                {
                    "item_id": int(row["item_id"]),
                    "label": row["label"],
                    "note": row["note"],
                    "source": row["source"],
                }
                for row in csv.DictReader(handle)
            )
    human_path = root / "data/labels/unans_second_pass_human.csv"
    with open(human_path, encoding="utf-8-sig", newline="") as handle:
        second_rows = list(csv.DictReader(handle))
    second_ids = {int(row["item_id"]) for row in second_rows}
    behavior_by_id = {item_id: answer_by_id[item_id] for item_id in second_ids}
    merged, report = merge_second_pass(first_rows, second_rows, behavior_by_id)

    output_path = root / "data/labels/final_v2.csv"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite merged labels file: {output_path}")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["item_id", "label", "note", "source", "first_pass_label"],
        )
        writer.writeheader()
        writer.writerows(merged)

    print(f"Total: {report['n_total']}")
    print(f"Second-pass: {report['n_second_pass']}")
    print(f"Agreement: {report['n_agree']} of {report['n_second_pass']}")
    for group in ("abstained", "answered"):
        values = report["agreement_by_behavior"][group]
        print(f"Agreement ({group}): {values['agree']} of {values['n']}")
    print(f"Label counts: {report['label_counts']}")
