# Day 10 experiment plan

## Goal

Find at most one change (or a small chain of one-factor changes) that reliably improves the
Day 9 ticket-category model on unseen tickets. Report what helped, what did not, and what the
evidence can and cannot support.

## Fixed context

| Item | Value |
|---|---|
| Data | `data/tickets.csv`, frozen from Day 9 (seed 42) |
| Clean rows | 2,259 |
| Development | 1,920 oldest tickets |
| Test | 339 newest tickets (ends 2025-12-31) |
| Folds | 5 expanding `TimeSeriesSplit`, shared by every experiment |
| Baseline | Complement NB, TF-IDF word 1-2, `min_df=2`, channel/priority, `alpha=1` |
| Primary metric | macro-F1 (all four queues count) |
| Secondary | accuracy, per-class precision/recall/F1, shipping recall/precision |
| Selection data | development folds only |
| Test policy | frozen choice, then one score on seed-42 historical test and one on locked seed 314 |

## Hypotheses and one-factor changes

Each row changes one thing relative to its parent. The chain records why each step exists.

| # | Hypothesis | Change | Parent | Expected direction |
|---|---|---|---|---|
| E1 | Rare/misspelled tokens carry signal; `min_df=2` discards them | `min_df` 2 -> 1 | B0 | small gain, especially single-topic typos |
| E2 | Day 9's typo errors need sub-word matching | add `char_wb` 3-5 grams to word grams | B0 | shipping/account recall up |
| E3 | `channel`/`priority` are random, so dropping them removes noise | text only | B0 | neutral |
| E4 | CNB `alpha` is untuned; smoothing may matter | choose `alpha` in 3 inner folds | B0 | small gain |
| E5 | Day 9's logistic regression may improve with `C` tuning | choose `C` in 3 inner folds, balanced | B0 | maybe close the gap to CNB |
| E6 | A linear SVM should beat generative NB, holding Day 9's weighting policy | LinearSVC `C=1`, `class_weight=balanced` | B0 | gain |
| E7 | Balanced weights may over-correct with a discriminative margin | same SVM, `class_weight=None` | E6 | gain or neutral |
| E8 | Tuning `C` is better than the default | choose `C` in 3 inner folds | E7 | small gain if E7 is not at the optimum |
| E9 | Shipping is rare; up-weight it | `class_weight={"shipping": 2}` | E7 | recall up, precision down |
| E10 | A decision threshold is cheaper than retraining | add `log(1.2)` to shipping score | E7 | recall up, macro-F1 ? |

E4, E5 and E8 are **nested**: the hyperparameter is chosen on inner expanding folds cut only
from the outer training block. The outer validation row never influences its own prediction.
E9 and E10 isolate class weighting and the decision rule without changing features.

## Decision rule (fixed before the final run)

A candidate is adopted only when all three hold:

1. **Mean paired gain > standard deviation of the paired gain** over the five dev folds.
2. **Positive in at least 4 of 5 folds.**
3. **Mean gain positive on every replication seed** (43, 104, 2025).

The paired gain uses identical folds and identical rows, so fold difficulty cancels. The rule is
a heuristic; the ticket-level bootstrap CI is reported alongside it and is the better
uncertainty statement.

## Metrics and costs

A misrouted ticket costs a manual re-route and a slower reply. Low recall leaves a team's
tickets in the wrong queue; low precision sends a team work it does not own. Both matter, and
the classes are imbalanced (billing 32%, technical 39%, account 18%, shipping 11% in dev).
Macro-F1 is therefore primary; accuracy can look good while a rare queue is poor.

Per-class precision/recall/F1 is reported for the baseline, the balanced SVM, the shipping
up-weight and the final SVM. A separate decision-rule curve reports shipping precision/recall
as the score boost grows, so the cost trade-off is visible even when macro-F1 falls.

## Test protocol

- Seed-42 historical test: already scored once in Day 9. We score the final model once here and
  treat the result as a **consistency check**, not a fresh holdout.
- Locked seed 314: generated only in `finalize`, after the table and choice are frozen. Both the
  Day 9 baseline and the final SVM are fitted on its development 85% and scored once on its 15%
  test. This is the clean check.
- Replication seeds 43/104/2025: used to reject fragile dev winners (notably E1), not for test
  claims.

## What would falsify the improvement claim

- A locked-test paired CI that includes zero (it did: -0.0032, 95% CI -0.0400 to +0.0322).
- A dev gain that is smaller than its fold std or present in fewer than four folds.
- A dev gain that reverses on any replication seed (E1 did on seed 2025).
- A per-class regression that matters more than the macro gain (e.g. shipping recall collapse).

## Known risks

- Synthetic data gives an unrealistically clean phrase signal and a built-in ambiguity floor.
- Five folds make fold-level std noisy; the bootstrap CI is more trustworthy.
- Tuning multiple candidates on seed 42 invites selection bias; replication and the locked seed
  are the guard.
- The test sets are small (~340 rows), so a ±0.02 difference is not resolvable with confidence.
- `min_df=1` looked like a +0.011 winner on seed 42 and failed replication. This is the exact
  failure mode the rule is designed to catch.

## Deviation log

- The initial exploration also tested raw counts, unigrams, sublinear TF-IDF, uniform CNB priors,
  a CNB + calibrated-SVM soft vote, ridge/SGD, feature selection and per-shipping thresholds.
  None produced a dev gain that survived the rule, so they are not in the main table; the final
  configuration was chosen before the locked test was generated.
