"""Controlled experiment machinery: one fold definition, nested tuning, paired tests.

The test set is deliberately absent from every function in this module. Selection
only ever receives the development split.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit

from data import FEATURES, LABELS, TARGET

N_SPLITS = 5
INNER_SPLITS = 3
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 2026

# Pre-registered decision rule (written in docs/experiment_plan.md before the run):
#   a change is adopted only if
#   1. mean paired gain over the 5 dev folds > std of that gain,
#   2. it is positive in at least 4 of 5 folds, and
#   3. its mean gain is positive on every fresh-seed replication.
RULE = ("mean paired gain > std; positive in >=4/5 folds; "
        "positive mean gain on all replication seeds")


def folds(dev, n_splits=N_SPLITS):
    """Expanding-window folds: train on the past, validate on the next block."""
    return list(TimeSeriesSplit(n_splits=n_splits).split(dev))


def confidence(model, X):
    """A comparable confidence score: max probability, or SVM top-two margin."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X).max(axis=1)
    scores = np.asarray(model.decision_function(X))
    if scores.ndim == 1:
        return np.abs(scores)
    part = np.sort(scores, axis=1)
    return part[:, -1] - part[:, -2]


def cross_validate(factory, dev, collect_oof=True):
    """Score one fixed configuration on the shared dev folds."""
    macro, accuracy, oof = [], [], []
    for k, (tr, va) in enumerate(folds(dev)):
        train, val = dev.iloc[tr], dev.iloc[va]
        model = factory().fit(train[FEATURES], train[TARGET])
        pred = model.predict(val[FEATURES])
        macro.append(_macro_f1(val[TARGET].to_numpy(), pred))
        accuracy.append(float(accuracy_score(val[TARGET], pred)))
        if collect_oof:
            oof.append(pd.DataFrame({"fold": k, "pred": pred,
                                     "confidence": confidence(model, val[FEATURES])},
                                    index=val.index))
    return {"macro_f1": macro, "accuracy": accuracy,
            "oof": pd.concat(oof) if collect_oof else None, "chosen": None}


def _macro_f1(y_true, pred):
    return float(f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0))


def _inner_folds(train, n_splits=INNER_SPLITS):
    """Smaller expanding folds cut only from an outer training block."""
    return list(TimeSeriesSplit(n_splits=n_splits).split(train))


def nested_cv(dev, make_factory, grid, label):
    """Choose one hyperparameter inside each outer training block, then score the outer val.

    This is the honest estimate for a tuned procedure: no outer validation row
    influences the choice of the hyperparameter used to predict it.
    """
    macro, accuracy, oof, chosen, inner_log = [], [], [], [], []
    for k, (tr, va) in enumerate(folds(dev)):
        train, val = dev.iloc[tr], dev.iloc[va]
        best_value, best_score = grid[0], -np.inf
        inner = _inner_folds(train)
        for value in grid:
            inner_scores = []
            for itr, iva in inner:
                part = train.iloc[itr]
                model = make_factory(value).fit(part[FEATURES], part[TARGET])
                inner_scores.append(_macro_f1(train.iloc[iva][TARGET].to_numpy(),
                                              model.predict(train.iloc[iva][FEATURES])))
            mean_inner = float(np.mean(inner_scores))
            inner_log.append({"fold": k, "value": value, "inner_macro_f1": round(mean_inner, 4)})
            if mean_inner > best_score:
                best_value, best_score = value, mean_inner
        model = make_factory(best_value).fit(train[FEATURES], train[TARGET])
        pred = model.predict(val[FEATURES])
        macro.append(_macro_f1(val[TARGET].to_numpy(), pred))
        accuracy.append(float(accuracy_score(val[TARGET], pred)))
        chosen.append(best_value)
        oof.append(pd.DataFrame({"fold": k, "pred": pred,
                                 "confidence": confidence(model, val[FEATURES])},
                                index=val.index))
    return {"macro_f1": macro, "accuracy": accuracy, "oof": pd.concat(oof),
            "chosen": chosen, "label": label, "inner_log": inner_log}


def paired_stats(delta):
    delta = np.asarray(delta, dtype=float)
    return {"mean": round(float(delta.mean()), 4),
            "std": round(float(delta.std(ddof=1)), 4) if len(delta) > 1 else 0.0,
            "positive": int((delta > 0).sum()), "n": int(len(delta)),
            "fold_deltas": [round(float(x), 4) for x in delta]}


def passes_rule(stats, replication_means=()):
    """Apply the pre-registered rule and return (bool, human-readable reason)."""
    reason = []
    ok = True
    if not stats["mean"] > stats["std"]:
        ok = False
        reason.append("mean gain not above fold std")
    if stats["positive"] < stats["n"] - 1:
        ok = False
        reason.append(f"positive in only {stats['positive']}/{stats['n']} folds")
    if replication_means and not all(m > 0 for m in replication_means):
        ok = False
        reason.append("failed on at least one replication seed")
    return ok, ("passes rule" if ok else "; ".join(reason))


def bootstrap_paired(y_true, pred_ref, pred_new, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Paired ticket-level bootstrap CI for the macro-F1 difference (new - reference)."""
    y_true = np.asarray(y_true)
    pred_ref = np.asarray(pred_ref)
    pred_new = np.asarray(pred_new)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = _macro_f1(y_true, pred_new) - _macro_f1(y_true, pred_ref)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, n, size=n)
        draws.append(_macro_f1(y_true[pick], pred_new[pick])
                     - _macro_f1(y_true[pick], pred_ref[pick]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"observed": round(float(observed), 4),
            "mean": round(float(np.mean(draws)), 4),
            "ci95_low": round(float(low), 4), "ci95_high": round(float(high), 4),
            "reps": reps, "seed": seed}


def bootstrap_metric(y_true, pred, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Ticket-level bootstrap CI for one macro-F1 score."""
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = _macro_f1(y_true, pred)
    draws = [_macro_f1(y_true[pick], pred[pick])
             for pick in (rng.integers(0, n, size=n) for _ in range(reps))]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"observed": round(float(observed), 4),
            "ci95_low": round(float(low), 4), "ci95_high": round(float(high), 4),
            "reps": reps, "seed": seed}


def per_class_records(y_true, pred):
    """Per-class precision/recall/F1/support in a JSON-friendly form."""
    from sklearn.metrics import classification_report
    report = classification_report(y_true, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {label: {"precision": round(float(report[label]["precision"]), 4),
                    "recall": round(float(report[label]["recall"]), 4),
                    "f1": round(float(report[label]["f1-score"]), 4),
                    "support": int(report[label]["support"])} for label in LABELS}
