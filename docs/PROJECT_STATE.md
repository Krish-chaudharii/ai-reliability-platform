# Project State

## Scope (decided)
Evaluation reliability layer for LLM apps: judge-vs-human agreement, bias probes, confidence intervals, and regression testing.

## Environment
Windows, Python 3.12, venv in .venv. Gemini API free tier, model gemini-3.1-flash-lite.

## Current milestone
M1: evaluation data, model calls, runner, and initial scoring and agreement metrics.

## Done
- Dataset loader.
- Gemini call with retries.
- Evaluation runner with JSONL save that refuses to overwrite an existing run.
- Labels loader.
- Baseline text-match scorer and LLM judge.
- Agreement and Cohen's kappa metrics.
- 20 passing tests.
- First run: data/runs/run_001.jsonl and its hand labels, data/labels/run_001_labels.csv, are tracked in Git on purpose because the labels refer to those exact answers. Never regenerate run_001.

## Next
Update docs, add robustness to the API call, add caching of LLM calls, then build a bigger, cleaner dataset with 100+ items.

## Known issues
- Dataset questions 3, 4, 8, and 10 are vague or open-ended.
- Some references may be out of date.
- Metrics do not check list lengths.
- Comparison scripts assume complete IDs.
- Results so far on 10 items: text matcher kappa -0.05; LLM judge kappa 0.00. LLM judge agreement is 0.70 only because 7 of 10 labels are "correct"; the judge missed all 3 partly_correct answers. Ten items is too few to conclude anything.

## Lessons
- Check git status before git add; add files by name.
- .env and .venv are not in Git: recreate them after a fresh clone.
