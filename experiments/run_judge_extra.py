import argparse
import csv
import functools
import json
import time
from pathlib import Path

from reliab.cache import ResponseCache, make_key
from reliab.judge import build_passage_judge_prompt, judge_passage
from reliab.llm import ask_model
from reliab.runner import load_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--variant", choices=("blind", "reference"), default="blind")
    parser.add_argument("--run-file", default="data/runs/pilot_run_001.jsonl")
    parser.add_argument("--dataset", default="data/eval/squad_pilot_v1.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    print(f"Run file: {args.run_file}; dataset: {args.dataset}")
    results = load_results(root / args.run_file)
    references: dict[int, list[str]] = {}
    with open(root / args.dataset, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            alternatives = [value.strip() for value in row["alt_references"].split(" | ") if value.strip()]
            references[int(row["item_id"])] = alternatives or [row["reference"].strip()]

    output = root / f"data/runs/pilot_judge_001_{args.variant}_{args.tag}.jsonl"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing judge file: {output}")
    cache = ResponseCache(root / "data/cache/llm_cache.sqlite")
    rows: list[dict[str, str | int]] = []
    for index, result in enumerate(results, start=1):
        accepted = None if args.variant == "blind" else references.get(result.item_id, [result.reference])
        prompt = build_passage_judge_prompt(result.question, result.context, result.answer, accepted)
        was_cached = cache.get(make_key(args.model, prompt, args.sample_id)) is not None
        label, raw_reply = judge_passage(
            result, accepted, args.model, cache=cache, sample_id=args.sample_id,
            ask=functools.partial(ask_model, retries=args.retries),
        )
        rows.append({
            "item_id": result.item_id,
            "variant": args.variant,
            "judge_model": args.model,
            "sample_id": args.sample_id,
            "label": label,
            "raw_reply": raw_reply,
        })
        if not was_cached:
            time.sleep(4.5)
        if index % 10 == 0:
            print(f"{args.variant}: processed {index}/{len(results)} items")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
