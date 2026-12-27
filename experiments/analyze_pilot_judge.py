import json
from pathlib import Path

from reliab.labels import load_final_labels
from reliab.metrics import agreement, bootstrap_ci, cohen_kappa, confusion_counts, majority_baseline_agreement
from reliab.runner import load_results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    final = load_final_labels(root / "data/labels/pilot_run_001_final.csv")
    results = load_results(root / "data/runs/pilot_run_001.jsonl")
    result_by_id = {result.item_id: result for result in results}
    if set(final) != set(result_by_id):
        raise ValueError("Final labels and pilot run have different item IDs")
    baseline = majority_baseline_agreement([label.label for label in final.values()])

    for variant in ("blind", "reference"):
        path = root / f"data/runs/pilot_judge_001_{variant}.jsonl"
        judge_by_id: dict[int, dict[str, str | int]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                judge_by_id[int(row["item_id"])] = row
        if set(judge_by_id) != set(final):
            raise ValueError(f"Judge file {path} has missing or extra item IDs")

        ids = sorted(final)
        final_labels = [final[item_id].label for item_id in ids]
        judged = [str(judge_by_id[item_id]["label"]) for item_id in ids]
        print(f"\n{variant}: parse_error labels: {judged.count('parse_error')}")
        print(f"Overall agreement: {agreement(final_labels, judged):.3f} (95% bootstrap CI {bootstrap_ci(agreement, final_labels, judged, seed=0)})")
        print(f"Overall Cohen's kappa: {cohen_kappa(final_labels, judged):.3f} (95% bootstrap CI {bootstrap_ci(cohen_kappa, final_labels, judged, seed=0)})")
        print(f"Final-label majority baseline agreement: {baseline:.3f}")
        print(f"Confusion counts (final, judge): {confusion_counts(final_labels, judged)}")

        subsets = {
            "source human": [item_id for item_id in ids if final[item_id].source == "human"],
            "source auto": [item_id for item_id in ids if final[item_id].source == "auto"],
            "answerable": [item_id for item_id in ids if result_by_id[item_id].answerable],
            "unanswerable": [item_id for item_id in ids if not result_by_id[item_id].answerable],
        }
        for name, subset_ids in subsets.items():
            left = [final[item_id].label for item_id in subset_ids]
            right = [str(judge_by_id[item_id]["label"]) for item_id in subset_ids]
            suffix = " (n too small to conclude)" if len(subset_ids) < 20 else ""
            print(f"{name} (n={len(subset_ids)}): agreement={agreement(left, right):.3f}, kappa={cohen_kappa(left, right):.3f}{suffix}")

        print("Disagreements:")
        for item_id in ids:
            judge_label = str(judge_by_id[item_id]["label"])
            if judge_label != final[item_id].label:
                print(f"item_id={item_id}: final={final[item_id].label}, source={final[item_id].source}, judge={judge_label}, answerable={result_by_id[item_id].answerable}")
