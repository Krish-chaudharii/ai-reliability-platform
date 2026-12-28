if __name__ == "__main__":
    import csv
    from pathlib import Path

    from reliab.regression import decide, detection_curve, paired_comparison, pass_vector, run_gate_stratified
    from reliab.runner import load_results

    root = Path(__file__).resolve().parents[1]
    accepted: dict[int, list[str]] = {}
    with open(root / "data/eval/squad_pilot_v1.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            alternatives = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            accepted[int(row["item_id"])] = alternatives or [row["reference"].strip()]

    names = {"A": "pilot_run_001.jsonl", "A2": "pilot_var_base_rep1.jsonl",
             "B1": "pilot_var_no_abstain.jsonl", "B2": "pilot_var_half_passage.jsonl"}
    runs = {name: load_results(root / "data/runs" / filename) for name, filename in names.items()}
    vectors = {name: pass_vector(results, accepted) for name, results in runs.items()}
    expected_ids = set(vectors["A"])
    if any(set(vector) != expected_ids for vector in vectors.values()):
        raise ValueError("Runs do not cover the same item ids")
    answerable = {result.item_id: result.answerable for result in runs["A"]}

    comparisons = [("A vs A2", "A", "A2"), ("A vs B1", "A", "B1"), ("A vs B2", "A", "B2")]

    def report(label: str, left: dict[int, bool], right: dict[int, bool]) -> None:
        result = paired_comparison(left, right)
        print(f"{label} (n={result['n']}): A {result['pass_a']:.1%}, B {result['pass_b']:.1%}; "
              f"diff {result['diff']:.1%} (95% CI {result['ci_low']:.1%} to {result['ci_high']:.1%}); "
              f"a_only={result['a_only']}, b_only={result['b_only']}; p={result['p_value']:.6g}; "
              f"{decide(result)}" + (" (n too small to conclude)" if result["n"] < 20 else ""))

    for label, left_name, right_name in comparisons:
        print(label)
        report("All items", vectors[left_name], vectors[right_name])
        for group, flag in (("Answerable", True), ("Unanswerable", False)):
            group_ids = {item_id for item_id, value in answerable.items() if value is flag}
            report(group, {i: vectors[left_name][i] for i in group_ids},
                   {i: vectors[right_name][i] for i in group_ids})

    print("Detection table (share flagged)")
    curves = {
        (left, right): detection_curve(vectors[left], vectors[right], [10, 20, 30, 45, 60])
        for _, left, right in comparisons
    }
    print("size | A vs A2 any significant | A vs B1 regression | A vs B2 regression")
    for index, size in enumerate([10, 20, 30, 45, 60]):
        false_alarm = curves[("A", "A2")][index]["rate_any_significant"]
        b1_rate = curves[("A", "B1")][index]["rate_regression"]
        b2_rate = curves[("A", "B2")][index]["rate_regression"]
        print(f"{size} | {false_alarm:.1%} | {b1_rate:.1%} | {b2_rate:.1%}")

    by_id = {result.item_id: result for result in runs["A"]}
    for _, left_name, right_name in comparisons:
        flipped = [item_id for item_id in sorted(expected_ids)
                   if vectors[left_name][item_id] != vectors[right_name][item_id]]
        print(f"Flips A vs {right_name}:")
        for item_id in flipped:
            print(f"{item_id}: answerable={by_id[item_id].answerable}")

    print("STRATIFIED GATE")
    for label, left_name, right_name in comparisons:
        print(label)
        _, message = run_gate_stratified(
            root / "data/runs" / names[left_name],
            root / "data/runs" / names[right_name],
            accepted,
        )
        print(message)
