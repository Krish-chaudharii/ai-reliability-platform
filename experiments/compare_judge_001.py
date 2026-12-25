from pathlib import Path

from reliab.judge import judge_answer
from reliab.labels import load_labels
from reliab.runner import load_results
from reliab.scoring import contains_match

results = load_results(Path("data/runs/run_001.jsonl"))
labels = load_labels(Path("data/labels/run_001_labels.csv"))

for r in results:
    human = labels[r.item_id].label
    match = contains_match(r.answer, r.reference)
    judge = judge_answer(r.question, r.reference, r.answer)
    print(f"{r.item_id:>2} | human: {human:<15} | match: {match!s:<5} | judge: {judge}")