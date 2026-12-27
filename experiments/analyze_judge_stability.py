import argparse
import json
from pathlib import Path

from reliab.labels import load_final_labels
from reliab.metrics import (
    agreement,
    bootstrap_ci,
    cohen_kappa,
    confusion_counts,
    majority_baseline_agreement,
)
from reliab.runner import load_results
from reliab.stability import compare_label_sets


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rep-tag", required=True)
    parser.add_argument("--other-tag")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    final = load_final_labels(root / "data/labels/pilot_run_001_final.csv")
    results = load_results(root / "data/runs/pilot_run_001.jsonl")
    result_by_id = {result.item_id: result for result in results}

    def read_judge(path: Path) -> dict[int, dict[str, str | int]]:
        rows: dict[int, dict[str, str | int]] = {}
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    rows[int(row["item_id"])] = row
        except FileNotFoundError as exc:
            raise ValueError(f"Judge file not found: {path}") from exc
        if set(rows) != set(final):
            raise ValueError(f"Judge file {path} has missing or extra item IDs")
        return rows

    if set(final) != set(result_by_id):
        raise ValueError("Final labels and pilot run have different item IDs")
    original = read_judge(root / "data/runs/pilot_judge_001_blind.jsonl")
    repeat = read_judge(root / f"data/runs/pilot_judge_001_blind_{args.rep_tag}.jsonl")
    other = (
        read_judge(root / f"data/runs/pilot_judge_001_blind_{args.other_tag}.jsonl")
        if args.other_tag is not None else None
    )
    ids = sorted(final)
    final_by_id = {item_id: final[item_id].label for item_id in ids}
    original_by_id = {item_id: str(original[item_id]["label"]) for item_id in ids}
    repeat_by_id = {item_id: str(repeat[item_id]["label"]) for item_id in ids}
    other_by_id = (
        {item_id: str(other[item_id]["label"]) for item_id in ids}
        if other is not None else None
    )

    def report_pair(name: str, left: dict[int, str], right: dict[int, str]) -> None:
        left_labels = [left[item_id] for item_id in ids]
        right_labels = [right[item_id] for item_id in ids]
        agr = agreement(left_labels, right_labels)
        kap = cohen_kappa(left_labels, right_labels)
        print(f"{name}: agreement={agr:.3f} (95% CI {bootstrap_ci(agreement, left_labels, right_labels, seed=0)}), "
              f"kappa={kap:.3f} (95% CI {bootstrap_ci(cohen_kappa, left_labels, right_labels, seed=0)})")

    comparison = compare_label_sets(original_by_id, repeat_by_id)
    original_labels = [original_by_id[item_id] for item_id in ids]
    repeat_labels = [repeat_by_id[item_id] for item_id in ids]
    print("REPEATABILITY:")
    print(f"n_disagree={comparison['n_disagree']}, agreement={comparison['agreement']:.3f} "
          f"(95% CI {bootstrap_ci(agreement, original_labels, repeat_labels, seed=0)}), "
          f"kappa={comparison['kappa']:.3f} "
          f"(95% CI {bootstrap_ci(cohen_kappa, original_labels, repeat_labels, seed=0)})")
    for item_id in comparison["changed_ids"]:
        print(f"item_id={item_id}: original={original_by_id[item_id]}, repeat={repeat_by_id[item_id]}, "
              f"final={final[item_id].label}, source={final[item_id].source}, "
              f"answerable={result_by_id[item_id].answerable}")

    print("Agreement against final labels:")
    report_pair("repeat", final_by_id, repeat_by_id)
    report_pair("original blind", final_by_id, original_by_id)
    print(f"Final-label majority baseline agreement: "
          f"{majority_baseline_agreement([final_by_id[item_id] for item_id in ids]):.3f}")

    if other is not None and other_by_id is not None:
        other_model = str(other[ids[0]]["judge_model"])
        print(f"OTHER MODEL: {other_model}; parse_error labels={list(other_by_id.values()).count('parse_error')}")
        report_pair("other vs final", final_by_id, other_by_id)
        print(f"Confusion counts (final, other): "
              f"{confusion_counts([final_by_id[item_id] for item_id in ids], [other_by_id[item_id] for item_id in ids])}")
        report_pair("other vs original blind", original_by_id, other_by_id)
        print("Items differing from original blind:")
        for item_id in ids:
            if other_by_id[item_id] != original_by_id[item_id]:
                print(f"item_id={item_id}: original={original_by_id[item_id]}, other={other_by_id[item_id]}")

    subsets = {
        "source human": [item_id for item_id in ids if final[item_id].source == "human"],
        "source auto": [item_id for item_id in ids if final[item_id].source == "auto"],
        "answerable": [item_id for item_id in ids if result_by_id[item_id].answerable],
        "unanswerable": [item_id for item_id in ids if not result_by_id[item_id].answerable],
    }
    for name, subset_ids in subsets.items():
        final_subset = [final_by_id[item_id] for item_id in subset_ids]
        repeat_subset = [repeat_by_id[item_id] for item_id in subset_ids]
        suffix = " (n too small to conclude)" if len(subset_ids) < 20 else ""
        repeat_agreement = agreement(
            [original_by_id[item_id] for item_id in subset_ids], repeat_subset
        )
        if other_by_id is None:
            print(f"{name} (n={len(subset_ids)}): repeatability agreement={repeat_agreement:.3f}{suffix}")
        else:
            other_subset = [other_by_id[item_id] for item_id in subset_ids]
            other_agreement = agreement(final_subset, other_subset)
            print(f"{name} (n={len(subset_ids)}): repeatability agreement={repeat_agreement:.3f}; "
                  f"other vs final agreement={other_agreement:.3f}{suffix}")

    if other is None:
        print("OTHER MODEL: not run")
