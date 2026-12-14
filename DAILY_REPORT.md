# Daily report: Day 10

- **Developer:** Abhay Gour
- **Assignment:** Day 10 - Improving ML model performance
- **Date:** 2026-12-14
- **Repository:** https://github.com/halcer-abhay-0005/Day_10_improving_ml_model_performance.git
- **Pull Request:** N/A — no pull request created

- **Topics learned:** bias/variance and learning curves; regularization and nested
  hyperparameter search; class weighting, thresholding and per-class metrics; experiment
  tracking with fixed folds, replication seeds, config fingerprints and a locked test.
- **What I can explain without notes:** why a dev winner must not be trusted after one seed
  (`min_df=1` gained +0.011 on seed 42 but lost -0.002 on seed 2025); why nested CV is needed
  when a hyperparameter is chosen; why macro-F1 is primary when all four queues matter; why
  balancing weights can lower macro-F1; and why a lower-accuracy operating point can be better
  if a missed rare-class ticket is much more expensive.
- **Implementation completed:** shared Day 9 data/folds; five diagnostic artefacts (learning
  curves, confusion matrices, per-class errors, error-by-kind table, confidence/coverage
  analysis); eleven one-factor experiments with nested tuning, class weights and a decision-rule
  curve; paired bootstrap CIs; replication on three fresh seeds; one locked fresh-seed test;
  a saved final model and a 13-test protocol suite.
- **Tests/experiment results:** 13 passed in ~2.5 s (`results/pytest.log`). Baseline CNB dev
  macro-F1 0.7735 ± 0.0328. Unweighted LinearSVC dev 0.7915 ± 0.0276, paired gain +0.0180
  ± 0.0099, positive 5/5, bootstrap 95% CI +0.0003 to +0.0326; replicated on seeds 43/104/2025
  (+0.0143, +0.0239, +0.0105). Historical test 0.7797 vs Day 9 0.757. **Locked seed 314:
  0.7420 vs baseline 0.7452, delta -0.0032, 95% CI -0.0400 to +0.0322.** No improvement is
  claimed; Day 9 CNB remains the deployment default.
- **One bug or challenge and its root cause:** the most instructive challenge was the
  `min_df=1` false positive. It passed the dev rule with +0.0108 ± 0.0049 and 5/5 folds, but the
  gain reversed on replication seed 2025. Root cause: a single 5-fold split has enough variance
  to produce a small winner by chance, and I had also looked at several preprocessing variants.
  Fix: pre-register the replication gate and a locked seed before the final run; the rule now
  rejects E1. A smaller code bug: `np.array_split` on a pandas DataFrame returned ndarrays, so
  the confidence-decile helper failed; replaced it with `iloc` chunks.
- **One design decision and why:** select the model on development folds only, freeze the config
  before opening test, and keep the Day 9 CNB as the deployment default when the locked test is
  neutral. This prevents the historical test (already seen in Day 9) from becoming a second
  validation set and avoids claiming a gain the evidence does not support.
- **Blocker and what I tried:** no hard blocker. The main difficulty was distinguishing a real
  +0.02 dev effect from seed noise; I addressed it with three replication seeds, paired
  bootstrapping and a locked seed rather than adding more test looks.
- **Tomorrow's plan:** move to Day 11; revisit the SVM only if a larger prospective test is
  available, and consider a confidence-based human-triage threshold as an operational policy.

> **Note on the result:** the assignment asks which changes helped. On validation, one did:
> unweighted LinearSVC (`C=1`) with a +0.018 macro-F1 gain. On the clean locked test it did not
> confirm (+/-0.003, CI includes zero). Reporting that honestly is the Day 10 deliverable; the
> baseline is not silently replaced, and no unsupported improvement claim is made.
