import csv
import json
import time
from pathlib import Path

from reliab.cache import ResponseCache, make_key
from reliab.judge import build_passage_judge_prompt, judge_passage
from reliab.runner import load_results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = load_results(root / "data/runs/pilot_run_001.jsonl")
    references: dict[int, list[str]] = {}
    with open(root / "data/eval/squad_pilot_v1.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            alternatives = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            references[int(row["item_id"])] = alternatives or [row["reference"].strip()]

    model = "gemini-3.1-flash-lite"
    cache = ResponseCache(root / "data/cache/llm_cache.sqlite")
    variants = ("blind", "reference")
    outputs = {variant: root / f"data/runs/pilot_judge_001_{variant}.jsonl" for variant in variants}
    existing = [path for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing judge file: {existing[0]}")
    for variant in variants:
        output = outputs[variant]
        rows: list[dict[str, str | int]] = []
        for index, result in enumerate(results, start=1):
            accepted = None if variant == "blind" else references.get(result.item_id, [result.reference])
            prompt = build_passage_judge_prompt(result.question, result.context, result.answer, accepted)
            was_cached = cache.get(make_key(model, prompt)) is not None
            label, raw_reply = judge_passage(result, accepted, model, cache=cache)
            rows.append({"item_id": result.item_id, "variant": variant, "judge_model": model,
                         "label": label, "raw_reply": raw_reply})
            if not was_cached:
                time.sleep(4.5)
            if index % 10 == 0:
                print(f"{variant}: processed {index}/{len(results)} items")
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
