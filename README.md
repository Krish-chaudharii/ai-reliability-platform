# AI Reliability & Evaluation Platform

A research prototype that asks one question about LLM applications:
**when a change is made, can we tell a real regression from noise, and can
we trust the judge that says so?**

It is not a replacement for tools like Ragas or DeepEval. It builds a small
evaluation pipeline and measures the reliability of its own parts: the
labels, the LLM judge, and the regression test.

Status: early prototype, 60-item pilot. All results below are from small
samples with wide uncertainty. Nothing here is claimed to be novel or
production-ready.

## What it does

1. Runs a passage-based question-answering app (Gemini free tier) on
   SQuAD 2.0 questions, half answerable and half not answerable from the
   passage.
2. Labels the answers with objective rules plus a small hand-labelled set,
   and audits how well those rules agree with a human.
3. Runs an LLM judge (with and without gold answers) and measures its
   agreement with the labels, with bootstrap confidence intervals.
4. Measures judge repeatability.
5. Compares two versions of the app as paired pass/fail results (exact
   McNemar test plus a bootstrap interval) and exposes a gate that fails
   when a change is a significant regression in any item type.

## Results (60-item pilot)

All numbers are copied from `docs/RESULTS_LOG.md`.

**Judge vs labels (n = 60; majority baseline agreement 0.850)**

| Judge | Agreement (95% CI) | Cohen's kappa (95% CI) |
|---|---|---|
| Blind (no gold answers) | 0.817 (0.717 to 0.900) | 0.247 (-0.091 to 0.564) |
| Reference (gold answers shown) | 0.817 (0.717 to 0.900) | 0.368 (0.044 to 0.630) |

Neither judge beats the "always say correct" baseline on raw agreement, and
the two variants cannot be told apart at this sample size. Re-running the
blind judge changed 2 of 60 verdicts and moved its kappa from 0.247 to
0.167, which is about the size of the gap between the two variants.

**Label quality.** Of the 60 final labels, 51 come from rules and 9 from a
human. In a blind audit, the human agreed with the rules on 3 of 6
audited items. All six were abstentions on adversarial "unanswerable"
questions, where the dataset's answer key and a careful reader can
disagree.

**Regression testing (objective pass/fail, n = 60)**

| Change to the app | Pooled test | Stratified gate |
|---|---|---|
| Same prompt, rerun | no change (p = 1) | OK |
| Abstain instruction removed | regression (-15.0 points, p = 0.012) | flagged: pooled, unanswerable (p = 0.004) |
| Passage cut to its first half | no change (-11.7 points, p = 0.14) | flagged: answerable (-36.7 points, p = 0.003) |

The pooled score missed the half-passage regression, because answerable
items dropped while unanswerable items improved, so the changes partly
cancelled. Testing each item type separately catches it. How often a
15-point pooled drop is flagged depends on sample size: 25% of 30-item
subsamples, 60% of 45-item subsamples, and 100% at all 60 items.

## Repository layout

```
src/reliab/      dataset.py, llm.py, cache.py, runner.py, prompts.py,
                 squad.py, labels.py, autolabel.py, review.py, scoring.py,
                 judge.py, metrics.py, stability.py, regression.py
tests/           93 tests; no test calls a real API
experiments/     scripts that run and analyse each experiment
data/eval/       datasets (SQuAD 2.0 pilot sample, small Delhi/Noida set)
data/runs/       saved model answers and judge verdicts (JSONL)
data/labels/     rule-based, human and merged final labels
docs/            labelling guide, decisions, project state, results log
```

## Setup

Requires Python 3.11 or newer (developed on 3.12).

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

To make new API calls, create a `.env` file with `GEMINI_API_KEY=...`.
Never commit it. Every response is cached locally in `data/cache/`.

## Reproducing the analyses (no API key needed)

The saved runs are in the repository, so the analyses run offline:

```
python experiments\analyze_pilot_judge.py
python experiments\analyze_judge_stability.py --rep-tag rep1
python experiments\analyze_regression.py
python experiments\regression_gate.py --baseline data\runs\pilot_run_001.jsonl --candidate data\runs\pilot_var_half_passage.jsonl
```

The gate prints its verdict and exits with code 1 on a regression.
Saved runs are never overwritten by accident; the saving functions refuse
unless told otherwise. Re-running a model call may give different answers,
which is why runs are saved with their labels.

## Limitations

- 60 items is small. Intervals are wide, and many differences above are
  not statistically distinguishable.
- Only 9 labels are human; 51 come from rules. In the audit, the rules
  matched the human on 3 of 6 items.
- The pass/fail rule used for regression testing is a proxy for
  correctness and depends on the dataset's answerable flag.
- The stratified gate was designed after the pooled test missed the
  half-passage case, and was evaluated on the same data. That shows the
  design works on that case, not how it performs on unseen regressions.
- One rerun pair is thin evidence on the false-alarm rate. Detection
  rates by sample size come from subsamples of the same 60 items, so they
  are only a rough guide.
- The same model writes the answers and judges them. No cross-model judge
  has been run: a second judge model (Gemma 4) returned server errors and
  was not used.
- Passage-based questions come from one source (Wikipedia-derived), and
  only one model was evaluated.

## Data and licence

`data/eval/squad_pilot_v1.csv` is a 60-item sample (seed 42) of the
SQuAD 2.0 development set (Rajpurkar, Jia and Liang, "Know What You Don't
Know: Unanswerable Questions for SQuAD", ACL 2018), whose passages come
from Wikipedia. It is licensed CC BY-SA 4.0, and the sample carries the
same licence. See `data/eval/SQUAD_SOURCE.md`. The code licence is yet to
be chosen.