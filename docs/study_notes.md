# Day 10 study notes

Four hours of study, with the required output for each block and the technical-viva answers.
Numbers refer to `results/results.json`.

## 1. Bias and variance — 60 min

**Underfitting (high bias):** training and validation are both poor and close together; adding
capacity or better features helps. **Overfitting (high variance):** training is much better than
validation; the gap grows with capacity and validation may get worse. **Generalization** is the
validation/test score, not the training score. A learning curve plots both against training-set
size: a large persistent gap suggests variance; both curves low and close suggests bias; both
converging high suggests the model and data are adequate.

**Diagnosis of this project**

- Baseline CNB: training macro-F1 ~0.846, validation ~0.774. Validation rises from 0.628 at 192
  mean training rows to 0.774 at 960. It is not underfitting, but it has a modest gap and a
  plateau: more data helps a little, more capacity is not the obvious fix.
- Final SVM: training ~0.943, validation ~0.792. The gap is larger (~0.15), so the SVM is more
  variance-prone in-sample, yet it generalizes slightly better on dev. Default `C=1` is already
  a regularized choice; tuning `C` did not reliably improve validation.
- The remaining error is mostly irreducible in this generator: vague tickets (72% baseline
  error), two-topic tickets (39%), and mislabeled tickets (95%+). No model can recover a label
  that is absent from the text or contradictory.
- Failure modes to watch: (a) a dev winner that is just fold noise (`min_df=1`); (b) a model
  that improves macro-F1 by sacrificing a rare queue; (c) test reuse making a score look better
  than it is.

**Required output — likely failure modes:** variance from a high-dimensional text model on 1.9k
rows; label noise and deliberate ambiguity; selection noise from only five folds; rare-class
metrics hidden by accuracy; test-set reuse. The experiment design addresses each: regularization,
per-class metrics, replication, bootstrapping, and a locked test.

## 2. Regularization and tuning — 60 min

**Regularization.** L2 in logistic regression/SVM shrinks coefficients; `C` is the inverse
strength (small `C` = stronger regularization). CNB `alpha` is additive smoothing: large alpha
flattens class-conditional word evidence, small alpha trusts rare words. Both are fitted inside
the pipeline, so vectorizer statistics also come only from the training fold.

**Search strategy.** Grid search inside each outer training block (nested CV), three inner
expanding folds, score macro-F1. This is slower than tuning on the outer validation folds but
gives an honest estimate of the *procedure*. The final model uses the library default `C=1`
because nested tuning chose 1.0 in four of five folds and added only +0.0045 ± 0.0101 over fixed
`C=1` (positive in 1/5 folds). Tuning alpha similarly added +0.0057 ± 0.0076 (4/5 folds), below
the fold std.

**Validation discipline.** One shared fold definition; no test access in the experiment code;
one candidate chain, each step changing one factor; pre-registered rule; replication seeds;
locked seed. The Day 9 baseline is re-scored on the same folds rather than comparing across days
or across different splits.

**Required output — controlled tuning plan:** parent config -> one change -> same five folds ->
paired delta and fold consistency -> nested estimate if a hyperparameter was chosen -> replication
-> only then a test score. This is what `docs/experiment_plan.md` records.

## 3. Class imbalance — 60 min

**Class weights** multiply the loss (or adjust the decision prior) so errors on rare classes
cost more. They shift the operating point: recall on the minority usually rises, precision
usually falls, and macro-F1 may rise or fall. On this data, balanced SVM weights *lowered*
macro-F1 from 0.7915 to 0.7640; shipping `x2` lowered it to 0.7832 while moving shipping
precision/recall/F1 from 0.763/0.678/0.718 to 0.690/0.706/0.698. The model was already
predicting shipping reasonably; extra weight mostly bought recall with more false shipping
routing.

**Resampling risks.** Duplicating minority rows or SMOTE-style synthetic text can (a) put near
copies of the same ticket in train and validation, inflating scores; (b) change the class prior
away from deployment; (c) create unrealistic word combinations; (d) make per-class precision
meaningless. Never resample the test set. If resampling is tried, it must happen inside each
training fold and the validation prior must stay natural. This project used weights/thresholds
instead, which preserve the data.

**Thresholds.** A score boost is a decision-rule change, not a new model. At 1.2 the shipping
score multiplier gives shipping 0.706/0.706/0.706, but macro-F1 falls 0.7915 -> 0.7863. At 2.0,
shipping recall reaches 0.794 but precision falls to 0.469 and macro-F1 to 0.7348. If a missed
shipping ticket cost, say, five times a false shipping route, the cost-weighted optimum could be
different; that is an operations decision, not a macro-F1 decision.

**Required output — metrics for rare classes:** report per-class precision, recall and F1, plus
the confusion matrix, not only accuracy. For shipping, report recall (missed queue) and precision
(extra work) separately; macro-F1 is the aggregate. A triage threshold should be set from the
confidence/coverage curve (bottom decile 52.5% error vs top decile 0.6%).

## 4. Experiment tracking — 60 min

**Random seeds.** Data seed 42; bootstrap 2026; replication 43/104/2025; locked 314. Folds are
deterministic (`TimeSeriesSplit`), TF-IDF and LinearSVC are deterministic, no shuffling. The same
row order is used everywhere.

**Experiment table.** Each row stores: id, one-factor change, parent, config JSON + SHA-256
fingerprint, per-fold macro-F1, mean/std, accuracy, paired delta/std, positive-fold count, rule
result, replication values, decision and notes. Files: `results/experiment_table.csv` and
`results/results.json`. This makes a comparison reproducible without remembering the notebook
state.

**Reproducible comparisons.** The fold indices and row counts are saved. Every experiment uses
`cross_validate` with the same `folds(dev)`. Nested experiments log the chosen hyperparameter per
outer fold. The final model is saved with its config fingerprint (`results/final_model.joblib`,
`results/final_config.json`).

**Error analysis.** Out-of-fold development predictions only: 319 baseline errors, 302 SVM
errors; 238 shared, 81 only baseline, 64 only SVM. Error rate by generator `kind` isolates vague,
two-topic and mislabeled failure modes. Confidence deciles and a coverage curve turn the margin
into an operational triage rule.

**Required output — record every meaningful change:** the table above, plus the deviation log in
`docs/experiment_plan.md`, which lists the exploratory variants that did not survive the rule.

## Technical viva — answers without notes

**1. How do you recognize overfitting?**
Training performance is substantially better than validation performance, and the gap grows as
capacity or feature count increases while validation stops improving or worsens. On a learning
curve the training line stays high and the validation line lags; adding data narrows the gap.
Here the SVM trains at ~0.943 macro-F1 but validates at ~0.792, a ~0.15 gap, so it is
variance-prone; the CNB gap is ~0.07. A single high training score is not evidence of
generalization.

**2. Why should the test set not be used repeatedly for tuning?**
Every look at test leaks information into human/model choices, so the test score becomes an
optimistic selection score rather than an unbiased estimate. With enough attempts, noise alone
produces an apparent winner (multiple comparisons). Once test influences a decision, it is a
second validation set and no longer a holdout. Here all ranking used dev folds; the historical
test was opened once for the final model, and the clean check was a fresh locked seed.

**3. What changes when class weights are applied?**
The loss or decision prior is reweighted, moving the decision boundary toward the minority
class. Recall for the weighted class usually rises, precision usually falls, and the effect on
macro-F1 depends on the starting point. In this project balanced weights lowered macro-F1 from
0.7915 to 0.7640; shipping `x2` traded precision for recall and lowered macro-F1 to 0.7832. Class
weights do not add information; they encode costs.

**4. Can a model with lower accuracy still be better? Explain.**
Yes. Accuracy weights every ticket equally; routing costs do not. A model that catches more
shipping tickets at the cost of a few extra false shipping routes can be better even with lower
accuracy. In the boost study, a 2.0 shipping multiplier raised shipping recall from 0.678 to
0.794 but cut accuracy from 0.811 to 0.764 and macro-F1 to 0.735. If a missed shipping ticket is
much more expensive than a false route, that lower-accuracy operating point could be preferable;
the decision must be made with per-class costs, not accuracy alone. Conversely, the final SVM's
higher accuracy (0.811 vs 0.801) did not by itself prove it was better—the locked test was neutral.
