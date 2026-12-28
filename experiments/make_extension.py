import csv
from pathlib import Path

from reliab.squad import sample_extension, write_extension_csv


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    pilot_path = root / "data" / "eval" / "squad_pilot_v1.csv"
    source_path = root / "data" / "raw" / "dev-v2.0.json"
    output_path = root / "data" / "eval" / "squad_pilot_v2_extra.csv"

    with pilot_path.open(encoding="utf-8-sig", newline="") as f:
        pilot_rows = list(csv.DictReader(f))
    exclude_contexts = {row["context"] for row in pilot_rows}
    rows = sample_extension(source_path, exclude_contexts, 45, 45, 43)

    pilot_source_ids = {row["source_id"] for row in pilot_rows}
    source_ids = {row["source_id"] for row in rows}
    contexts = {row["context"] for row in rows}
    if source_ids & pilot_source_ids:
        raise ValueError("Extension contains source_ids from the v1 pilot")
    if contexts & exclude_contexts:
        raise ValueError("Extension contains contexts from the v1 pilot")

    write_extension_csv(rows, output_path, 61)
    answerable_count = sum(row["answerable"] for row in rows)
    unanswerable_count = sum(not row["answerable"] for row in rows)
    print(f"Items by answerable flag: true={answerable_count}, false={unanswerable_count}")
    print(f"Item id range: 61 to {60 + len(rows)}")
    print("No new source_ids or contexts appear in the v1 pilot.")
