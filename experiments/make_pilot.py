from pathlib import Path

from reliab.squad import sample_pilot, write_pilot_csv


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output_path = root / "data" / "eval" / "squad_pilot_v1.csv"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    rows = sample_pilot(
        root / "data" / "raw" / "dev-v2.0.json",
        n_answerable=30,
        n_unanswerable=30,
        seed=42,
    )
    write_pilot_csv(rows, output_path)
    answerable_count = sum(row["answerable"] for row in rows)
    print(f"Wrote {len(rows)} items: {answerable_count} answerable, {len(rows) - answerable_count} unanswerable")
