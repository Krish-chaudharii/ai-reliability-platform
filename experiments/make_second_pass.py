if __name__ == "__main__":
    import csv
    from pathlib import Path

    from reliab.review import build_review_markdown, shuffled_order
    from reliab.runner import load_results
    from reliab.secondpass import behavior, select_second_pass_ids

    root = Path(__file__).resolve().parents[1]
    batches = (
        ("data/runs/pilot_run_001.jsonl", "data/labels/pilot_run_001_final.csv"),
        ("data/runs/pilot_var_ext_base.jsonl", "data/labels/ext_001_final.csv"),
    )
    all_results = []
    final_rows = []
    result_ids: set[int] = set()
    batch_sizes: list[int] = []
    for run_file, labels_file in batches:
        results = load_results(root / run_file)
        for result in results:
            if result.item_id in result_ids:
                raise ValueError(f"The two runs share item id {result.item_id}")
            result_ids.add(result.item_id)
        with open(root / labels_file, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, fieldnames=None))
        all_results.extend(results)
        final_rows.extend(
            {
                "item_id": int(row["item_id"]),
                "label": row["label"],
                "note": row["note"],
                "source": row["source"],
            }
            for row in rows
        )
        batch_sizes.append(len(results))

    answerable_by_id = {result.item_id: result.answerable for result in all_results}
    selected_ids = select_second_pass_ids(final_rows, answerable_by_id)
    by_id = {result.item_id: result for result in all_results}
    ordered = shuffled_order([by_id[item_id] for item_id in selected_ids], seed=5)

    review_path = root / "data/review/unans_second_pass_review.md"
    labels_path = root / "data/labels/unans_second_pass_human.csv"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    if labels_path.exists():
        raise FileExistsError(f"Refusing to overwrite second-pass labels template: {labels_path}")
    review_path.write_text(build_review_markdown(ordered), encoding="utf-8")
    with open(labels_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "label", "note"])
        writer.writeheader()
        writer.writerows({"item_id": item.item_id, "label": "", "note": ""} for item in ordered)

    selected = set(selected_ids)
    selected_by_batch = []
    start = 0
    for size in batch_sizes:
        ids = {result.item_id for result in all_results[start : start + size]}
        selected_by_batch.append(len(selected.intersection(ids)))
        start += size
    counts = {"abstained": 0, "answered": 0}
    for item_id in selected_ids:
        counts[behavior(by_id[item_id].answer)] += 1
    print(f"Selected total: {len(selected_ids)}")
    print(f"Selected by batch: {selected_by_batch[0]} (pilot_run_001), {selected_by_batch[1]} (ext_001)")
    print(f"Abstentions: {counts['abstained']}; answers: {counts['answered']}")
    print(f"Wrote {review_path}")
    print(f"Wrote {labels_path}")
