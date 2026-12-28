import argparse
import functools
from pathlib import Path

from reliab.cache import ResponseCache
from reliab.dataset import load_passage_items
from reliab.llm import ask_model
from reliab.prompts import PROMPT_VARIANTS
from reliab.runner import run_eval, save_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=PROMPT_VARIANTS, required=True)
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dataset", default="data/eval/squad_pilot_v1.csv")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--retries", type=int, default=8)
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}")
    items = load_passage_items(Path(args.dataset))
    cache = ResponseCache(Path("data/cache/llm_cache.sqlite"))
    results = []
    for start in range(0, len(items), 10):
        batch = items[start:start + 10]
        results.extend(run_eval(
            batch,
            model=args.model,
            cache=cache,
            prompt_fn=PROMPT_VARIANTS[args.variant],
            min_interval=4.5,
            sample_id=args.sample_id,
            ask=functools.partial(ask_model, retries=args.retries),
        ))
        print(f"Completed {min(start + len(batch), len(items))}/{len(items)} items")
    output_path = Path(f"data/runs/pilot_var_{args.tag}.jsonl")
    save_results(results, output_path)
    print(f"Saved {len(results)} results")
