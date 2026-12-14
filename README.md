# Day 10: Improving the Day 9 ticket-routing model

Controlled experiments around the Day 9 support-ticket classifier (`account` / `billing` /
`shipping` / `technical`). Every change is measured on the same five time-ordered development
folds. The test split is opened only after the experiment table and the choice are frozen.

**Honest headline:** the unweighted linear SVM was the only challenger that passed the
pre-registered validation rule and replicated across fresh training seeds. It improved
development macro-F1 from **0.7735 to 0.7915 (+0.0180, 5/5 folds)** and the historical test
from **0.757 to 0.7797**. However, the pre-registered locked fresh-seed test did **not** confirm
the gain: **0.7420 vs 0.7452 (-0.0032, 95% CI -0.0400 to +0.0322)**. Therefore **no reliable
improvement is claimed**, and the **Day 9 Complement NB remains the deployment default**. The
SVM is documented as a validation-selected challenger for a larger confirmatory test.

## Setup and run

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/data.py        # optional: rewrites data/tickets.csv (seed 42)
.venv/bin/pytest -q                 # 13 tests
.venv/bin/python src/run_experiments.py   # ~30 s; writes results/
```

Developed on Python 3.15.2 with scikit-learn 1.9.1. The frozen Day 9 dataset is included, so
the optional first command is not needed to reproduce the numbers.

## Data and protocol

- **Data:** 3,000 synthetic tickets, 2,259 after exact-text dedup and missing-label removal.
  Newest 15% are test (339); the other 1,920 are development. Dates are chronological; the test
  starts where development ends.
- **Folds:** five expanding-window `TimeSeriesSplit` folds shared by every experiment
  (validation blocks of 320 rows, training history 320 -> 1,600 rows).
- **Test protection:** `run_experiments(dev)` has no access to test. The test split is loaded
  only in `finalize`, after the table is written. A test asserts the selection function's only
  parameter is `dev`.
- **Decision rule, fixed before the final run:** a change is adopted only if (1) mean paired
  dev gain > std of that gain, (2) it is positive in at least 4/5 folds, and (3) its mean gain
  is positive on **every** fresh-seed replication. Exploratory runs on seed 42 were used to pick
  candidates, which is exactly why replication and a locked seed are required.
- **Replication seeds:** 43, 104, 2025 (fresh generated data, never used for the final test).
- **Locked test:** seed 314, generated once in the final step and never used for any selection.

## Experiments

Each row changes one factor relative to its parent, so chains such as
`CNB -> SVM balanced -> SVM unweighted -> SVM C tuned` isolate one change at a time.
Full table, config fingerprints and fold values: `results/experiment_table.csv` / `.md` and
`results/results.json`.

| ID | One change | Parent | Macro-F1 | Paired delta | Folds+ | Rule | Decision |
|---|---|---|---|---|---|---|---|
| B0 | Day 9 Complement NB | - | 0.7735 | - | - | - | reference |
| E1 | preprocessing: `min_df` 2 -> 1 | B0 | 0.7843 | +0.0108 ± 0.0049 | 5/5 | pass on seed 42 | **rejected:** failed seed 2025 replication |
| E2 | preprocessing: add char 3-5 grams | B0 | 0.7667 | -0.0068 ± 0.0072 | 1/5 | fail | rejected: negative |
| E3 | drop `channel` / `priority` | B0 | 0.7730 | -0.0005 ± 0.0039 | 3/5 | fail | rejected: no effect |
| E4 | CNB `alpha`, nested inner CV | B0 | 0.7792 | +0.0057 ± 0.0076 | 4/5 | fail | rejected: mean < std |
| E5 | logistic `C`, nested inner CV | B0 | 0.7553 | -0.0182 ± 0.0149 | 0/5 | fail | rejected: below baseline |
| E6 | LinearSVC, `C=1`, balanced | B0 | 0.7640 | -0.0095 ± 0.0136 | 1/5 | fail | rejected: weights hurt |
| E7 | LinearSVC, `C=1`, unweighted | B0 | **0.7915** | **+0.0180 ± 0.0099** | **5/5** | **pass** | **selected on dev; test neutral** |
| E8 | LinearSVC `C`, nested inner CV | E7 | 0.7960 | +0.0045 ± 0.0101 | 1/5 | fail | not adopted: no reliable increment |
| E9 | class weight `shipping x2` | E7 | 0.7832 | -0.0084 ± 0.0124 | 1/5 | fail | rejected: macro-F1 falls |
| E10 | decision rule `shipping score x1.2` | E7 | 0.7863 | -0.0052 ± 0.0093 | 1/5 | fail | rejected for macro-F1; trade-off logged |

Replication of the two dev-passing candidates (mean paired gain per fresh seed):

| Candidate | seed 43 | seed 104 | seed 2025 | Verdict |
|---|---|---|---|---|
| E1 `min_df=1` | +0.0005 | +0.0091 | **-0.0020** | not robust |
| E7 unweighted SVM | +0.0143 | +0.0239 | +0.0105 | robust direction |

The SVM's dev gain has a paired ticket-level bootstrap 95% CI of **+0.0003 to +0.0326**
(observed +0.0166), so even the development evidence is small. Nested C tuning (E8) chose
`C=1` in four of five folds and added only +0.0045 ± 0.0101 over E7 (1/5 folds); the default
`C=1` was retained rather than claiming a tuning gain.

## Diagnostics (Task A)

The baseline is **not underfitting**: training macro-F1 is about 0.846 and validation 0.774,
and validation rises with history (0.628 at 192 rows -> 0.774 at 960 mean rows). The SVM has a
larger train/validation gap (0.943 vs 0.792), i.e. more variance/overfit in-sample, but a better
validation score. Most remaining error is inseparable by construction:

- Out-of-fold errors by ticket kind (baseline -> SVM): vague **72.1% -> 61.4%**, two-topic
  **38.7% -> 37.8%**, single-topic **1.2% -> 1.2%**, mislabeled **95.3% -> 100%**.
- The SVM fixes 81 baseline errors and introduces 64 new ones; 238 tickets are wrong for both.
- Confidence is informative: the bottom decile has a **52.5%** error rate, the top decile
  **0.6%**. Auto-routing the most confident 50% keeps a **3.8%** error rate; routing 100% costs
  **18.9%**. This supports a human-triage threshold for low-confidence tickets, not a model
  change.

![Learning curves](results/learning_curve.png)
![Per-fold scores](results/fold_scores.png)

## Class imbalance and trade-offs

Macro-F1 is primary because all four queues matter and shipping is only 11% of development.
Per-class development F1 (baseline -> SVM):

| Class | Baseline F1 | SVM F1 | SVM precision / recall |
|---|---|---|---|
| account | 0.754 | 0.789 | 0.843 / 0.741 |
| billing | 0.829 | 0.821 | 0.787 / 0.858 |
| shipping | 0.681 | 0.718 | 0.763 / 0.678 |
| technical | 0.835 | 0.839 | 0.832 / 0.846 |

Class weighting did not help macro-F1. Balanced SVM weights scored 0.764 vs 0.7915 unweighted;
`shipping x2` scored 0.7832 and moved shipping precision/recall/F1 from 0.763/0.678/0.718 to
0.690/0.706/0.698. A pure decision-rule boost of 1.2 changed shipping to 0.706/0.706/0.706 and
lowered macro-F1 to 0.7863; a boost of 2.0 reached 0.794 shipping recall but only 0.469
precision / 0.590 F1 and macro-F1 0.7348. If a missed shipping ticket were much more expensive
than other errors, these are the knobs to revisit; for equal queue cost, they are worse.
Full curves: `results/rare_class_boost.csv`.

## Final selection and test evidence (Task D)

The validation-selected challenger is **E7: TF-IDF word 1-2 grams, `min_df=2`, channel and
priority metadata, `LinearSVC(C=1.0, class_weight=None)`** (config fingerprint
`94e0ba932414`).

| Test check | Baseline | Final SVM | Delta |
|---|---|---|---|
| Historical Day 9 split (339) | 0.776 acc / 0.757 macro-F1 | 0.7965 acc / **0.7797** macro-F1 | **+0.0227** macro-F1 |
| Locked fresh seed 314 (341) | 0.7683 acc / **0.7452** macro-F1 | 0.7713 acc / 0.7420 macro-F1 | **-0.0032**, 95% CI [-0.0400, +0.0322] |

The historical split was already scored once in Day 9, so it is a consistency check, not a
pristine holdout. The locked seed is the clean check, and it says the difference is
indistinguishable from zero. Class-level locked-test F1: account 0.672 -> 0.667, billing
0.774 -> 0.805, shipping 0.702 -> 0.674, technical 0.833 -> 0.822. The SVM trades a little
account/shipping/technical performance for billing.

**Decision:** keep the Day 9 Complement NB as the safe default. Do not claim the SVM improves
the baseline. If the team values SVM's precision profile or wants a linear margin for triage,
run a larger prospective test before switching. This is the correct outcome under the Day 10
rule: a validation-selected change that fails its locked check is not an improvement.

![Final locked-test confusion matrix](results/confusion_locked_test_final.png)

## Reproducibility and tracking

- Every experiment records its config fingerprint, parent config, per-fold macro-F1, paired
  delta, positive-fold count, rule result, replication values and decision in
  `results/experiment_table.csv` and `results/results.json`.
- The folds are deterministic and saved in `results/results.json` (`folds`), including train
  row counts and boundary indices. Every model sees exactly those folds.
- Seeds: data 42; bootstrap 2026; replication 43/104/2025; locked 314. `LinearSVC` and TF-IDF
  are deterministic; no shuffling is used.
- `results/final_model.joblib` is the model fitted on the full development set.
- Environment information (versions, rule, seeds) is stored under `environment` in `results/results.json`.
- Run log: `results/run.log`; test log: `results/pytest.log`; copies in `evidence/`.

## Assumptions and limitations

- **Synthetic data.** Scores do not transfer to real tickets. The generator deliberately makes
  8% vague tickets, 22% two-topic tickets and 3% mislabeled tickets, so a large error floor is
  built in.
- **Only five dev folds.** The paired rule is a heuristic, not a significance test; the
  bootstrap CI is the more honest uncertainty statement.
- **Small test sets.** The historical test has 339 rows and the locked test 341; macro-F1 CIs
  are roughly ±0.04, so a ±0.02 effect is hard to resolve.
- **Historical test reuse.** Day 9 already scored this split. The locked seed was generated
  fresh for Day 10, but one locked draw is still a single sample.
- **Metadata is random by construction.** Dropping `channel`/`priority` changed nothing
  (E3), so their inclusion is not evidence of signal; it is only consistency with Day 9.
- **No resampling was used** because duplicate/synthetic minority rows can leak across folds and
  distort per-class metrics. Class weights and score boosts were tested instead, and neither
  improved macro-F1.
- **No probability calibration** is claimed for the SVM; confidence is the top-two margin, not a
  calibrated probability.

## Repository layout

```
Day 10/
├── README.md, DAILY_REPORT.md, requirements.txt
├── data/tickets.csv                  # frozen Day 9 data
├── docs/experiment_plan.md           # pre-registered hypotheses, rule, test protocol
├── docs/study_notes.md               # 4-hour study outputs + viva answers
├── src/data.py, models.py, experiments.py, diagnose.py, run_experiments.py
├── tests/test_experiments.py         # 13 tests
├── results/                          # table, JSON, logs, plots, errors, model
└── evidence/run_output.txt, test_output.txt
```
