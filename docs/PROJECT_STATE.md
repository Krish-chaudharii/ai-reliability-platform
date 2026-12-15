# Project State

## Scope (decided)
Evaluation reliability layer for LLM apps: judge-vs-human agreement,
bias probes, confidence intervals, and regression testing with
statistical significance. Test subject: a small RAG QA app.

## Environment
Windows, Python 3.12.10, venv in .venv, pytest installed.
Working folder: C:\Users\hp954\ai-reliability-platform (cloned from GitHub).
API key lives in .env (never committed). Budget: Rs 0 (free tiers only).
LLM: Gemini API free tier, model gemini-3.1-flash-lite.

## Current milestone
M1: data model and runner.

## Done
- Repo, structure, pyproject.toml, dev dependencies.
- data/eval/qa_v0.csv: 10 starter questions (needs 100+ later).
- src/reliab/dataset.py: EvalItem, load_items() with validation.
- tests/test_dataset.py: 6 tests passing.
- src/reliab/llm.py: ask_model() calls Gemini over HTTP.
- src/reliab/runner.py: RunResult, run_eval(), save_results() (JSONL).
- First run saved to data/runs/run_001.jsonl (not tracked in Git).

## Next
Hand-label the 10 answers in run_001 (correct / partly / incorrect).
Then: score answers automatically and compare with the labels.

## Known issues
- Dataset Q3, Q4, Q8, Q10 are vague or open-ended (to be tagged by type).
- Some references may be wrong or outdated (e.g. Q6 metro lines).
- No caching yet: a failed run loses all answers.
- Run files in data/runs/ are untracked; decide later.

## Lessons
- Check git status before git add; add files by name.
- .env and .venv are not in Git: recreate them after a fresh clone.