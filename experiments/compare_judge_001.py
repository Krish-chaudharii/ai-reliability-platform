from pathlib import Path

from reliab.judge import judge_answer
from reliab.labels import load_labels
from reliab.metrics import agreement, cohen_kappa
from reliab.runner import load_results
from reliab.scoring import contains_match

results = load_results(Path("data/runs/run_001.jsonl"))
labels = load_labels(Path("data/labels/run_001_labels.csv"))

human_labels: list[str] = []
match_labels: list[str] = []
judge_labels: list[str] = []

for r in results:
    human = labels[r.item_id].label
    match = contains_match(r.answer, r.reference)
    judge = judge_answer(r.question, r.reference, r.answer)
    human_labels.append(human)
    match_labels.append("correct" if match else "incorrect")
    judge_labels.append(judge)
    print(f"{r.item_id:>2} | human: {human:<15} | match: {match!s:<5} | judge: {judge}")

print()
for name, other in [("match", match_labels), ("judge", judge_labels)]:
    a = agreement(human_labels, other)
    k = cohen_kappa(human_labels, other)
    print(f"{name}: agreement {a:.2f}, kappa {k:.2f}")