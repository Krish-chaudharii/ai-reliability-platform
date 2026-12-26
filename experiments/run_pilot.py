from pathlib import Path

from reliab.cache import ResponseCache
from reliab.dataset import load_passage_items
from reliab.prompts import build_passage_prompt
from reliab.runner import run_eval, save_results


if __name__ == "__main__":
    items = load_passage_items(Path("data/eval/squad_pilot_v1.csv"))
    cache = ResponseCache(Path("data/cache/llm_cache.sqlite"))
    results = []
    for start in range(0, len(items), 10):
        batch = items[start:start + 10]
        results.extend(run_eval(
            batch,
            model="gemini-3.1-flash-lite",
            cache=cache,
            prompt_fn=build_passage_prompt,
            min_interval=4.5,
        ))
        print(f"Completed {min(start + len(batch), len(items))}/{len(items)} items")
    save_results(results, Path("data/runs/pilot_run_001.jsonl"))
    print(f"Saved {len(results)} results")
