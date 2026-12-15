from pathlib import Path

from reliab.dataset import load_items
from reliab.runner import run_eval, save_results

items = load_items(Path("data/eval/qa_v0.csv"))
results = run_eval(items, model="gemini-3.1-flash-lite")
save_results(results, Path("data/runs/run_001.jsonl"))
print(f"Saved {len(results)} results")