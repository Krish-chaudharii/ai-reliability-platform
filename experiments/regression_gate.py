if __name__ == "__main__":
    import argparse
    import csv
    import sys
    from pathlib import Path

    from reliab.regression import run_gate, run_gate_stratified

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-drop", type=float, default=0.0)
    parser.add_argument("--pooled-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    accepted: dict[int, list[str]] = {}
    with open(root / "data/eval/squad_pilot_v1.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            alternatives = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            accepted[int(row["item_id"])] = alternatives or [row["reference"].strip()]
    gate = run_gate if args.pooled_only else run_gate_stratified
    code, message = gate(args.baseline, args.candidate, accepted, args.alpha, args.min_drop)
    print(message)
    sys.exit(code)
