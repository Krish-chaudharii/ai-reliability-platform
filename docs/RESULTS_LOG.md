# Results Log

Append-only. Never edit old rows; add new dated entries at the bottom.
All numbers are from small samples and carry wide uncertainty.
> Note: where sections 4, 5, 11 and 12 say "human", the labels were AI-assisted and human-checked, not independent human judgement. The Delhi/Noida labels in section 2 were made by the owner alone. Read section 13 first.

## 1. Project facts
- Python 3.12.10, pytest 9.2.0. Tests passing: 88.
- LLM: gemini-3.1-flash-lite (Gemini API free tier). Daily request cap
  seen: about 400 (397 used on the day of the regression runs).
- Gemma 4 31B (gemma-4-31b-it): repeated 503 errors (3 retries, then 8
  retries); not used.

## 2. Run 001: 10 closed-book Delhi/Noida questions (qa_v0)
Human labels: 7 correct, 3 partly_correct.
| Scorer | Agreement with human | Cohen's kappa |
|---|---|---|
| Always say "correct" (majority baseline) | 0.70 | 0.00 |
| Text-match scorer (reference phrase in answer) | 0.10 | -0.05 |
| First LLM judge (same model, no passage) | 0.70 | 0.00 |
- The judge said "correct" for all 10; it missed the 3 partly_correct.
- The text matcher agreed on 3 of 10 by hand count; the 0.10 comes from
  the script, which can only say correct or incorrect, so it can never
  match partly_correct.
- Illustration: a score of 3 out of 10 has a standard error of about
  14.5 percentage points.

## 3. Pilot dataset: SQuAD 2.0 dev sample
- Source file: 4,370,528 bytes; 35 articles; 11,873 questions; 5,945
  unanswerable. License CC BY-SA 4.0.
- Sample: 60 items (30 answerable, 30 unanswerable), seed 42, at most one
  question per paragraph.
- Sampler bug found and fixed: keeping the first question per paragraph by
  id left too few unanswerable candidates (ids of answerable questions sort
  first). Tests had passed because the fake data used unrealistic ids.

## 4. Pilot run 001 labels (60 items)
- Rule-based labels: 57 (51 correct, 6 incorrect); 3 items needed a
  human; 6 auto-labelled items were audited blind by the human.
- Human labelled 9 items (3 needed + 6 audit).
- Audit: human agreed with the rules on 3 of 6 (all six were abstentions
  on unanswerable items; the human disagreed on 3).
- Final labels: 51 correct, 9 incorrect (51 auto, 9 human).
- Majority baseline agreement: 0.850.

## 5. Passage-aware LLM judge vs final labels (n = 60)
| Judge | Agreement (95% CI) | Kappa (95% CI) |
|---|---|---|
| Blind (no gold answers) | 0.817 (0.717 to 0.900) | 0.247 (-0.091 to 0.564) |
| Reference (gold answers shown) | 0.817 (0.717 to 0.900) | 0.368 (0.044 to 0.630) |
| Blind, repeated | 0.817 (0.717 to 0.917) | 0.167 (-0.120 to 0.483) |
- Parse errors: 0 for both variants.
- Confusion (final, judge), blind: correct/correct 46; correct/incorrect
  5; incorrect/correct 6; incorrect/incorrect 3.
- Confusion, reference: correct/correct 44; correct/incorrect 7;
  incorrect/correct 4; incorrect/incorrect 5.
- Subsets, blind: human labels (n=9) agreement 0.889, kappa 0.727; auto
  (n=51) 0.804, kappa 0.056; answerable (n=30) 0.933, kappa -0.034;
  unanswerable (n=30) 0.700, kappa 0.201.
- Subsets, reference: human (n=9) 0.889, kappa 0.769; auto (n=51) 0.804,
  kappa 0.175; answerable (n=30) 1.000, kappa 1.000 (circular: labels
  and judge both used the gold answers); unanswerable (n=30) 0.633,
  kappa 0.162.
- Disagreements with final labels: 11 for each variant; reference judge
  11 of 11 on unanswerable items; blind judge 9 of 11 on unanswerable.

## 6. Judge repeatability (blind judge, same 60 items, run twice)
- 2 of 60 verdicts changed (items 52 and 53, both unanswerable, both
  incorrect to correct).
- Agreement between runs 0.967 (0.917 to 1.000); kappa 0.839 (0.569 to
  1.000).
- The rerun moved kappa against final labels from 0.247 to 0.167: the
  difference between blind and reference variants (0.247 vs 0.368) is of
  similar size to this noise.

## 7. Regression testing (objective pass/fail, n = 60)
Pass rule: unanswerable item passes if the model abstains; answerable
item passes if it does not abstain and its answer contains a gold answer.
| Comparison | A pass | B pass | Diff (95% CI) | A-only | B-only | p | Verdict |
|---|---|---|---|---|---|---|---|
| A vs A2 (same prompt, rerun) | 88.3% | 86.7% | -1.7% (-5.0 to 0.0) | 1 | 0 | 1 | no change |
| A vs B1 (no abstain instruction) | 88.3% | 73.3% | -15.0% (-25.0 to -5.0) | 10 | 1 | 0.0117 | regression |
| A vs B2 (half passage) | 88.3% | 76.7% | -11.7% (-25.0 to 1.7) | 12 | 5 | 0.1435 | no change |
Subsets:
- A vs B1: answerable (n=30) 93.3% to 93.3%, diff 0.0, p=1; unanswerable
  (n=30) 83.3% to 53.3%, diff -30.0% (-46.7 to -13.3), p=0.0039 (regression).
- A vs B2: answerable 93.3% to 56.7%, diff -36.7% (-56.7 to -16.7),
  p=0.0034 (regression); unanswerable 83.3% to 96.7%, diff +13.3% (3.3 to
  26.7), p=0.125.
- A vs A2: answerable 93.3% to 90.0%; unanswerable 83.3% to 83.3%.
- Finding: for the half-passage change, the pooled score missed a real
  regression because the unanswerable items improved and offset it.
Detection by subsample size (share of random subsamples flagged):
| Size | A vs A2 any significant | A vs B1 regression | A vs B2 regression (pooled) |
|---|---|---|---|
| 10 | 0.0% | 0.0% | 0.0% |
| 20 | 0.0% | 4.8% | 4.0% |
| 30 | 0.0% | 25.0% | 6.4% |
| 45 | 0.0% | 60.2% | 6.0% |
| 60 | 0.0% | 100.0% | 0.0% |
Items whose pass/fail flipped: A vs A2: 1 (item 29). A vs B1: 11 items.
A vs B2: 17 items (13 answerable, 4 unanswerable).

## 8. Story so far (initial to current)
1. Text matching: kappa -0.05 on 10 items (cannot see paraphrases or
   extra wrong claims).
2. First LLM judge: kappa 0.00 (approves everything).
3. Passage-aware judge on 60 items: kappa 0.25 (blind) and 0.37
   (reference), intervals wide; no variant clearly beats the 0.85
   majority baseline on raw agreement.
4. Regression gate: detects a 15-point drop in unanswerable behaviour at
   60 items; pooled scoring missed the half-passage change; stratified
   checks catch it.
Numbers from the 10-item set and the 60-item set use different data and
are not directly comparable.


## 9. Stratified regression gate (2026-12-28)
Commands run: `pytest` (93 passed), `python experiments\analyze_regression.py`
Method: pooled test at alpha 0.05; answerable and unanswerable tested
separately at alpha/2 = 0.025 (Bonferroni). Regression flagged if any test
says regression. Same pass/fail rule and data as section 7 (n = 60).
| Comparison | Pooled p | Answerable p | Unanswerable p | Flagged |
|---|---|---|---|---|
| A vs A2 (same prompt rerun) | 1 | 1 | 1 | none (OK) |
| A vs B1 (no abstain instruction) | 0.0117 | 1 | 0.0039 | pooled, unanswerable |
| A vs B2 (half passage) | 0.1435 | 0.0034 | 0.125 | answerable |
- The half-passage change, missed by the pooled-only gate in section 7,
  is now flagged through the answerable stratum (36.7-point drop).
- Strata have n = 30 each, so no small-stratum warning applies.
- Limits: the gate was designed after seeing the half-passage miss and
  tested on the same data, so this is not independent validation; one
  rerun pair is thin evidence for the false-alarm rate; detection rates by
  sample size are still only reported for the pooled test.
- Known cosmetic bug: the line "WARNING: no strata have n < 20" prints
  even when no stratum is small.


## 10. Extension dataset (2026-12-28)
Commands run: `pytest` (97 passed), `python experiments\make_extension.py`,
overlap checks on the two CSV files.
- File: data/eval/squad_pilot_v2_extra.csv; 90 items (45 answerable, 45
  unanswerable); item ids 61 to 150; seed 43; same SQuAD 2.0 dev file as
  the pilot.
- Overlap with the 60-item pilot: 0 shared question ids, 0 shared
  passages (checked directly on the two files).
- With the pilot, the combined dataset has 150 items (75 answerable, 75
  unanswerable).
- Tests: 93 before this change, 97 after (4 new tests for the extension
  sampler).
- No model has been run on these items yet. No labels exist for them yet.
- Requests planned (about 400 per day cap): base answers 90, blind judge
  90, reference judge 90, then three prompt variants (rerun, no abstain,
  half passage) 270; about 540 in total, to be spread over at least two
  days.  


## 11. Extension run and labels (2026-12-28)
Commands run: `python experiments\run_variant.py --variant base --dataset
data\eval\squad_pilot_v2_extra.csv --tag ext_base`;
`python experiments\make_autolabels.py --run-file
data\runs\pilot_var_ext_base.jsonl --dataset
data\eval\squad_pilot_v2_extra.csv --prefix ext_001 --audit-per-group 6`;
`python experiments\merge_labels.py --prefix ext_001 --run-file
data\runs\pilot_var_ext_base.jsonl`. Tests: 99 passed.
- Rule labels: 88 items (78 correct, 10 incorrect); 2 needed a human; 12
  audit items (6 answered-group, 6 unanswerable-group); 14 human labels.
- Final labels (n = 90): 78 correct, 11 incorrect, 1 partly_correct
  (76 from rules, 14 from the human).
- Audit, human vs rules: 9 of 12 overall (exact 95% CI 0.428 to 0.945);
  answerable group 6 of 6 (0.541 to 1.000); unanswerable group 3 of 6
  (0.118 to 0.882).
- Pilot audit was 3 of 6, all on unanswerable-group abstentions. Pooled
  across both batches, rules vs human on unanswerable-group abstentions:
  6 of 12 (0.211 to 0.789).
- Reading: rule labels are reliable on answered items, and unreliable on
  abstentions where the dataset says "unanswerable"; intervals are wide.
- Not yet done on the extension: judge runs, prompt variants.


## 12. Second-pass human labels (2027-01-02)
Commands run: `python experiments\make_second_pass.py`, then hand
labelling of 61 items, then `python experiments\merge_second_pass.py`.
Tests: 110 passed.
- Selected: every unanswerable-group item that a human had not labelled:
  61 items (23 pilot, 38 extension); 48 abstentions, 13 where the model
  answered. Sheet showed no earlier label.
- Human vs earlier rule label: 44 of 61 agree (exact 95% CI 0.592 to
  0.829). Abstained: 43 of 48 (0.773 to 0.965). Answered: 1 of 13 (0.002
  to 0.360).
- In 12 of 13 cases where the model answered an item the dataset marks
  unanswerable, the human judged the answer acceptable; the dataset's
  unanswerable mark does not reliably mean that no answer is supported.
- Label file data/labels/final_v2.csv: 150 items; 136 correct, 13
  incorrect, 1 partly_correct. Earlier files are unchanged.
- Consistency flag: the earlier hidden audit agreed with rules on
  abstentions in 6 of 12; this pass 43 of 48 (Fisher exact p about 0.005,
  unplanned comparison). Possible differences in care between the two
  labelling sessions; not yet checked by relabelling a sample.
- Judges have not yet been run on the extension items; the earlier judge
  results (sections 5 and 6) used pilot_run_001_final.csv and have not
  been re-analysed with final_v2.csv.


## 13. Correction: labelling process (2027-01-02)
Provenance of labels, as reported by the project owner:
- Delhi/Noida set (10 items, run 001): labelled by the owner alone, with
  web lookups; no AI assistance.
- SQuAD pilot, 9 hand-labelled items (first hidden audit): made with
  ChatGPT's help, cross-checked by the owner.
- SQuAD extension, 14 hand-labelled items (second hidden audit): made with
  ChatGPT's help, cross-checked by the owner.
- Second pass, 61 items (data/labels/unans_second_pass_human.csv): made
  with ChatGPT's help, with cross-checking where answers contradicted.
The extent of the cross-checking was not measured.
Consequences:
- In data/labels/final_v2.csv and in sections 4, 11 and 12, the value
  "human" means "AI-assisted, human-checked", not independent human
  judgement.
- The audit agreement figures (3 of 6, 9 of 12, 44 of 61, 43 of 48, 1 of
  13) measure agreement between rule labels and AI-assisted labels.
- The "consistency flag" in section 12 may reflect this process; not
  verified.
- The README text about human labels must be corrected before sharing.
Planned: the owner independently labels a random sample of 20 of the 150
items without any AI tool, and the agreement with the AI-assisted labels
is reported with a confidence interval.