# Project State

## Scope (decided)
Evaluation reliability layer for LLM apps: judge-vs-human agreement,
bias probes, confidence intervals, and regression testing with
statistical significance. Test subject: a small passage-based QA app.

## Environment
Windows, Python 3.12.10, venv in .venv. Gemini API free tier, model
gemini-3.1-flash-lite (daily request limit about 400; check AI Studio).
Gemma 4 (gemma-4-31b-it) repeatedly returned 503 errors; not used yet.
API key lives in .env (never committed). Response cache in data/cache/
(not tracked).

## Done (88 tests passing)
- Data: loaders; 10-item Delhi/Noida set (qa_v0); 60-item SQuAD 2.0 pilot
  (30 answerable, 30 unanswerable, seed 42, CC BY-SA 4.0, see
  data/eval/SQUAD_SOURCE.md).
- LLM calls: retries, reasoning-part handling, SQLite cache, sample_id
  for repeat runs. Runner refuses to overwrite saved runs.
- Prompt variants: base, no_abstain, half_passage.
- Labels: data/labels/pilot_run_001_final.csv (51 rule-based, 9 human;
  hidden audit agreement 3 of 6).
- Judges: passage-aware blind and reference variants. Metrics: agreement,
  Cohen's kappa, bootstrap intervals.
- Regression statistics: objective pass rule, paired comparison with
  bootstrap interval and exact McNemar test, detection-by-sample-size
  curve, gate command (experiments/regression_gate.py).

## Results so far (small samples, wide intervals)
- Run 001 (10 items): text matcher kappa -0.05, first LLM judge kappa 0.00.
- Pilot judges vs final labels: blind agreement 0.82 (kappa 0.25),
  reference 0.82 (kappa 0.37); majority baseline 0.85. Intervals overlap.
- Judge repeat on same items: 58 of 60 verdicts identical.
- Regression test, objective pass rate: same-prompt rerun no change
  (88.3% vs 86.7%). No-abstain prompt detected (-15 points, p=0.012, all
  in unanswerable items). Half-passage prompt NOT detected overall
  (-11.7 points, p=0.14) because answerable items dropped 36.7 points
  (p=0.003) while unanswerable items rose 13.3 points: pooled score hid a
  real regression.
- Detection by sample size (subsamples of the same 60 items): no-abstain
  drop flagged 25% at n=30, 60% at n=45, 100% at n=60.

## Next
1. Stratified gate: flag a regression if ANY item type regresses (no API).
2. Write the README with the results above and the limits below.
3. Optional: larger dataset (about 150 items) to firm up detection rates.

## Known issues and limits
- 51 of 60 labels come from rules; audit agreement 3 of 6; the disputed
  items are adversarial unanswerable questions.
- The objective pass rule is a proxy for correctness.
- Subsample detection rates are not independent; one rerun pair is thin
  evidence on false alarms.
- Same model writes answers and judges them; no cross-model judge yet.
- Dataset qa_v0 (Delhi/Noida) has vague items and possibly outdated
  references.

## Lessons
- Check git status before git add; add files by name.
- .env and .venv are not in Git: recreate them after a fresh clone.
- Never regenerate run files; labels refer to exact answers.
- A pooled score can hide a regression: always look at subsets.