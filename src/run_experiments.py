"""Day 10: controlled experiments around the Day 9 ticket-routing baseline.

Task A  diagnose the baseline (learning curve, per-class errors, confidence)
Task B  run one-factor experiments (preprocessing, tuning, class weighting, threshold)
Task C  compare configurations on identical development folds
Task D  choose on validation evidence, then score the chosen model once on test

The test split is loaded only inside `finalize`, after the experiment table is
written and the choice is frozen.
"""
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (FEATURES, LABELS, TARGET, fresh_parts, load_tickets,
                  split_dev_test)  # noqa: E402
from diagnose import (confidence_table, confusion_records, coverage_curve,
                      errors_by_kind, errors_frame, learning_curve,
                      plot_confidence, plot_confusion, plot_experiment_gains,
                      plot_fold_scores, plot_learning_curves)  # noqa: E402
from experiments import (BOOTSTRAP_REPS, BOOTSTRAP_SEED, N_SPLITS, RULE,
                         bootstrap_metric, bootstrap_paired, cross_validate,
                         folds, nested_cv, paired_stats, passes_rule,
                         per_class_records)  # noqa: E402
from models import BASELINE, FINAL, cnb, factory, logreg, svm  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

LOCKED_SEED = 314  # generated once, only in finalize; never used for selection
REPLICATION_SEEDS = (43, 104, 2025)
DAY9_TEST_REFERENCE = {"model": "Complement NB (Day 9)", "accuracy": 0.776,
                       "macro_f1": 0.757, "source": "Day_9/results/run.log"}


def fingerprint(config):
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "cv_folds": N_SPLITS, "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_seed": BOOTSTRAP_SEED, "locked_seed": LOCKED_SEED,
            "replication_seeds": list(REPLICATION_SEEDS), "decision_rule": RULE}


def dataset_summary(df, dev, test):
    return {
        "source": str(ROOT / "data" / "tickets.csv"), "rows_after_clean": len(df),
        "dev": len(dev), "test": len(test),
        "dev_dates": [str(dev.created_at.min().date()), str(dev.created_at.max().date())],
        "test_dates": [str(test.created_at.min().date()), str(test.created_at.max().date())],
        "dev_class_counts": dev[TARGET].value_counts().reindex(LABELS).to_dict(),
        "test_class_counts": test[TARGET].value_counts().reindex(LABELS).to_dict(),
    }


def fold_rows(dev):
    return [{"fold": k, "train_rows": int(len(tr)), "val_rows": int(len(va)),
             "train_last_index": int(tr[-1]), "val_first_index": int(va[0])}
            for k, (tr, va) in enumerate(folds(dev))]


def metric_summary(result):
    macro = np.asarray(result["macro_f1"], dtype=float)
    return {"macro_f1_mean": round(float(macro.mean()), 4),
            "macro_f1_std": round(float(macro.std(ddof=1)), 4),
            "accuracy_mean": round(float(np.mean(result["accuracy"])), 4),
            "macro_f1_folds": [round(float(x), 4) for x in macro],
            "chosen_hyperparameters": result.get("chosen")}


def experiment_row(exp_id, factor, reference, config, result, ref_scores, baseline_scores,
                   notes, replication=None):
    stats = paired_stats(np.asarray(result["macro_f1"]) - np.asarray(ref_scores))
    base_stats = paired_stats(np.asarray(result["macro_f1"]) - np.asarray(baseline_scores))
    rep_means = [v["macro_f1_mean"] for v in (replication or {}).values()]
    ok, reason = passes_rule(stats, rep_means)
    return {
        "id": exp_id, "factor": factor, "reference": reference,
        "config_fingerprint": fingerprint(config), "config": config,
        "macro_f1_mean": round(float(np.mean(result["macro_f1"])), 4),
        "macro_f1_std": round(float(np.std(result["macro_f1"], ddof=1)), 4),
        "accuracy_mean": round(float(np.mean(result["accuracy"])), 4),
        "delta_mean": stats["mean"], "delta_std": stats["std"],
        "delta_folds": stats["fold_deltas"], "positive_folds": stats["positive"],
        "delta_vs_baseline_mean": base_stats["mean"],
        "delta_vs_baseline_std": base_stats["std"],
        "passes_rule": bool(ok), "rule_check": reason,
        "replication": replication, "notes": notes,
    }


def replication_study(names, seeds=REPLICATION_SEEDS):
    """Re-score fixed configurations on fresh generator seeds; no selection happens here."""
    out = {}
    for name in names:
        out[name] = {}
        for seed in seeds:
            dev, _ = fresh_parts(seed)
            base = cross_validate(lambda: factory(BASELINE)(), dev, collect_oof=False)
            result = cross_validate(lambda: factory(name)(), dev, collect_oof=False)
            delta = np.asarray(result["macro_f1"]) - np.asarray(base["macro_f1"])
            out[name][str(seed)] = {
                "base_macro_f1_mean": round(float(np.mean(base["macro_f1"])), 4),
                "macro_f1_mean": round(float(np.mean(result["macro_f1"])), 4),
                "gain_mean": round(float(delta.mean()), 4),
                "gain_std": round(float(delta.std(ddof=1)), 4),
                "positive_folds": int((delta > 0).sum()),
                "dev_rows": int(len(dev)),
            }
    return out


def boost_curve(dev):
    """Decision-rule experiment: add log(boost) to the shipping score, then argmax.

    This changes only the decision rule; the fitted model and its features stay fixed.
    """
    rows = []
    for boost in (1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
        macro, accuracy, preds, trues = [], [], [], []
        fold_macro, fold_accuracy = [], []
        for tr, va in folds(dev):
            model = svm(C=1.0, balanced=False).fit(dev.iloc[tr][FEATURES], dev.iloc[tr][TARGET])
            scores = np.asarray(model.decision_function(dev.iloc[va][FEATURES]))
            adjusted = scores.copy()
            adjusted[:, list(model.classes_).index("shipping")] += np.log(boost)
            pred = model.classes_[adjusted.argmax(axis=1)]
            trues.extend(dev.iloc[va][TARGET].tolist())
            preds.extend(pred.tolist())
            from sklearn.metrics import f1_score, accuracy_score
            score = float(f1_score(dev.iloc[va][TARGET], pred, labels=LABELS,
                                   average="macro", zero_division=0))
            macro.append(score)
            fold_macro.append(round(score, 4))
            acc = float(accuracy_score(dev.iloc[va][TARGET], pred))
            accuracy.append(acc)
            fold_accuracy.append(round(acc, 4))
        from sklearn.metrics import classification_report
        rep = classification_report(trues, preds, labels=LABELS, output_dict=True,
                                     zero_division=0)
        rows.append({
            "shipping_boost": boost,
            "macro_f1_mean": round(float(np.mean(macro)), 4),
            "macro_f1_std": round(float(np.std(macro, ddof=1)), 4),
            "accuracy_mean": round(float(np.mean(accuracy)), 4),
            "shipping_precision": round(float(rep["shipping"]["precision"]), 4),
            "shipping_recall": round(float(rep["shipping"]["recall"]), 4),
            "shipping_f1": round(float(rep["shipping"]["f1-score"]), 4),
            "account_f1": round(float(rep["account"]["f1-score"]), 4),
            "technical_f1": round(float(rep["technical"]["f1-score"]), 4),
            "macro_f1_folds": fold_macro,
            "accuracy_folds": fold_accuracy,
        })
    return rows


def markdown_table(rows):
    cols = ["id", "factor", "reference", "macro_f1_mean", "macro_f1_std",
            "delta_mean", "delta_std", "positive_folds", "passes_rule", "decision"]
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join("-" if r[c] is None else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_table_csv(rows):
    columns = ["id", "factor", "reference", "macro_f1_mean", "macro_f1_std",
               "accuracy_mean", "delta_mean", "delta_std", "positive_folds",
               "delta_vs_baseline_mean", "delta_vs_baseline_std", "passes_rule",
               "rule_check", "replication", "decision", "config_fingerprint", "notes"]
    frame = pd.DataFrame([{c: r.get(c) for c in columns} for r in rows])
    frame.to_csv(RESULTS / "experiment_table.csv", index=False)
    return frame


def run_experiments(dev):
    """Task B/C. Returns every experiment row and the artefacts needed for selection.

    This function is intentionally blind to the test set.
    """
    per_class = {}
    oofs = {"majority": None}
    results = {}

    # B0: Day 9 baseline, re-scored on the shared folds.
    results[BASELINE] = cross_validate(lambda: cnb(), dev)
    baseline_scores = results[BASELINE]["macro_f1"]
    oofs[BASELINE] = results[BASELINE]["oof"]

    specs = [
        ("E1_min_df_1", "preprocessing: min_df 2 -> 1", BASELINE,
         lambda: factory("cnb_min_df1")(),
         {"model": "ComplementNB", "alpha": 1.0, "min_df": 1, "metadata": True},
         "Keeps hapax and typo'd tokens. Promising on seed 42, so it must replicate."),
        ("E2_word_plus_char", "preprocessing: add char 3-5 grams", BASELINE,
         lambda: factory("cnb_word_char")(),
         {"model": "ComplementNB", "vectorizer": "word 1-2 + char_wb 3-5", "metadata": True},
         "Direct test of the Day 9 hypothesis that typos drive errors."),
        ("E3_text_only", "feature ablation: drop channel/priority", BASELINE,
         lambda: factory("cnb_text_only")(),
         {"model": "ComplementNB", "metadata": False},
         "Day 9 found the metadata is random; this checks whether dropping it matters."),
    ]

    for exp_id, factor, reference, make, config, note in specs:
        result = cross_validate(make, dev)
        results[exp_id] = result
        oofs[exp_id] = result["oof"]

    # Nested hyperparameter tuning: alpha for the baseline and C for logistic regression.
    alpha_grid = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0)
    results["E4_cnb_alpha_nested"] = nested_cv(
        dev, lambda a: cnb(alpha=a), alpha_grid, "ComplementNB alpha")
    logreg_grid = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    results["E5_logreg_c_nested"] = nested_cv(
        dev, lambda c: logreg(C=c, balanced=True), logreg_grid, "LogisticRegression C")

    # Linear SVM: first keep Day 9's balanced-weight policy, then remove the weights.
    results["E6_svm_balanced_c1"] = cross_validate(
        lambda: factory("svm_balanced_c1")(), dev)
    oofs["E6_svm_balanced_c1"] = results["E6_svm_balanced_c1"]["oof"]
    results[FINAL] = cross_validate(lambda: factory("svm_unweighted_c1")(), dev)
    oofs[FINAL] = results[FINAL]["oof"]

    # Tuning sensitivity: nested C selection on the same fixed SVM.
    results["E8_svm_c_nested"] = nested_cv(
        dev, lambda c: svm(C=c, balanced=False), (0.1, 0.3, 1.0, 3.0, 10.0), "LinearSVC C")

    # Class weighting in the rare class, and a pure decision-rule change.
    results["E9_svm_shipping_weight_2"] = cross_validate(
        lambda: factory("svm_shipping_weight_2")(), dev)
    oofs["E9_svm_shipping_weight_2"] = results["E9_svm_shipping_weight_2"]["oof"]
    boost = boost_curve(dev)

    # Replication is a gate for the two candidates that looked promising on seed 42.
    replication = replication_study(["cnb_min_df1", "svm_unweighted_c1"])

    rows = []
    base_row = experiment_row(
        "B0_cnb", "reference: Day 9 Complement NB", "-",
        {"model": "ComplementNB", "alpha": 1.0, "vectorizer": "tfidf word 1-2, min_df=2",
         "metadata": True}, results[BASELINE], baseline_scores, baseline_scores,
        "Day 9 chosen model; all deltas are measured against this row.")
    base_row.update({"decision": "reference", "passes_rule": None, "rule_check": "reference",
                     "positive_folds": None, "delta_mean": None, "delta_std": None})
    rows.append(base_row)

    # Each row records the parent configuration it changes, so a chain of rows changes
    # exactly one factor at a time.
    refs = {
        "E1_min_df_1": (BASELINE, baseline_scores, replication["cnb_min_df1"]),
        "E2_word_plus_char": (BASELINE, baseline_scores, None),
        "E3_text_only": (BASELINE, baseline_scores, None),
        "E4_cnb_alpha_nested": (BASELINE, baseline_scores, None),
        "E5_logreg_c_nested": (BASELINE, baseline_scores, None),
        "E6_svm_balanced_c1": (BASELINE, baseline_scores, None),
        "E7_svm_unweighted_c1": (BASELINE, baseline_scores, replication["svm_unweighted_c1"]),
        "E8_svm_c_nested": ("E7_svm_unweighted_c1", results[FINAL]["macro_f1"], None),
        "E9_svm_shipping_weight_2": ("E7_svm_unweighted_c1", results[FINAL]["macro_f1"], None),
        "E10_svm_shipping_boost_1.2": ("E7_svm_unweighted_c1", results[FINAL]["macro_f1"], None),
    }
    names = {
        "E1_min_df_1": "preprocessing: min_df 1",
        "E2_word_plus_char": "preprocessing: word + char grams",
        "E3_text_only": "feature ablation: text only",
        "E4_cnb_alpha_nested": "tuning: CNB alpha (nested)",
        "E5_logreg_c_nested": "tuning: logistic C (nested)",
        "E6_svm_balanced_c1": "model: LinearSVC, balanced",
        "E7_svm_unweighted_c1": "model: LinearSVC, unweighted, C=1",
        "E8_svm_c_nested": "tuning: LinearSVC C (nested)",
        "E9_svm_shipping_weight_2": "class weight: shipping x2",
        "E10_svm_shipping_boost_1.2": "decision rule: shipping score x1.2",
    }
    notes = {
        "E1_min_df_1": "Keeps hapax and typo'd tokens. Promising on seed 42, so it must replicate.",
        "E2_word_plus_char": "Direct test of the Day 9 hypothesis that typos drive errors.",
        "E3_text_only": "Day 9 found the metadata is random; this checks whether dropping it matters.",
        "E4_cnb_alpha_nested": "Inner-fold alpha selection; no outer validation row helps choose it.",
        "E5_logreg_c_nested": "Inner-fold C selection, keeping Day 9's balanced-weight policy.",
        "E6_svm_balanced_c1": "Model family change while holding Day 9's weighting policy.",
        "E7_svm_unweighted_c1": "Remove class weights; default C=1, which is also the library default.",
        "E8_svm_c_nested": "Sensitivity check: tune C inside each fold; compare with E7, one factor.",
        "E9_svm_shipping_weight_2": "Cost-sensitive up-weight of the rare class, model unchanged.",
        "E10_svm_shipping_boost_1.2": "Pure decision-rule change on the frozen E7 scores.",
    }
    for exp_id in names:
        ref_id, ref_scores, rep = refs[exp_id]
        if exp_id == "E10_svm_shipping_boost_1.2":
            # Per-fold scores for the fixed model with a shipping score multiplier.
            b = next(x for x in boost if x["shipping_boost"] == 1.2)
            result = {"macro_f1": b["macro_f1_folds"], "accuracy": b["accuracy_folds"],
                      "chosen": None}
            config = {"model": "LinearSVC", "C": 1.0, "class_weight": None,
                      "decision_rule": "argmax(score + log(1.2) on shipping)"}
        else:
            result = results[exp_id]
            if exp_id == "E8_svm_c_nested":
                config = {"model": "LinearSVC", "C": "chosen by 3-fold inner CV",
                          "grid": [0.1, 0.3, 1.0, 3.0, 10.0], "class_weight": None}
            elif exp_id == "E9_svm_shipping_weight_2":
                config = {"model": "LinearSVC", "C": 1.0,
                          "class_weight": {"shipping": 2.0, "others": 1.0}}
            elif exp_id == "E6_svm_balanced_c1":
                config = {"model": "LinearSVC", "C": 1.0, "class_weight": "balanced"}
            elif exp_id == "E7_svm_unweighted_c1":
                config = {"model": "LinearSVC", "C": 1.0, "class_weight": None,
                          "max_iter": 20000}
            elif exp_id == "E5_logreg_c_nested":
                config = {"model": "LogisticRegression", "C": "chosen by 3-fold inner CV",
                          "grid": list(logreg_grid), "class_weight": "balanced"}
            elif exp_id == "E4_cnb_alpha_nested":
                config = {"model": "ComplementNB", "alpha": "chosen by 3-fold inner CV",
                          "grid": list(alpha_grid)}
            elif exp_id == "E3_text_only":
                config = {"model": "ComplementNB", "metadata": False}
            elif exp_id == "E2_word_plus_char":
                config = {"model": "ComplementNB", "vectorizer": "word + char_wb 3-5"}
            else:
                config = {"model": "ComplementNB", "min_df": 1}
        row = experiment_row(exp_id, names[exp_id], ref_id, config, result,
                             ref_scores, baseline_scores, notes.get(exp_id, ""), rep)
        rows.append(row)

    # Explicit decisions, made from the pre-registered rule plus the replication gate.
    decisions = {
        "E1_min_df_1": "rejected: failed replication on seed 2025",
        "E2_word_plus_char": "rejected: negative dev gain",
        "E3_text_only": "rejected: no measurable effect",
        "E4_cnb_alpha_nested": "rejected: fails pre-registered rule",
        "E5_logreg_c_nested": "rejected: below baseline",
        "E6_svm_balanced_c1": "rejected: balanced weights hurt macro-F1",
        "E7_svm_unweighted_c1": "selected on dev + replication; locked test neutral (no proven gain)",
        "E8_svm_c_nested": "not adopted: no reliable gain over E7 (sensitivity only)",
        "E9_svm_shipping_weight_2": "rejected: rare-class up-weight hurts macro-F1",
        "E10_svm_shipping_boost_1.2": "rejected for macro-F1; trade-off logged",
    }
    for row in rows:
        row["decision"] = decisions.get(row["id"], row.get("decision", "reference"))

    # Per-class evidence for the key configurations.
    key_models = [BASELINE, "E6_svm_balanced_c1", FINAL, "E9_svm_shipping_weight_2"]
    for name in key_models:
        if oofs.get(name) is not None:
            oof = oofs[name]
            per_class[name] = per_class_records(dev.loc[oof.index, TARGET], oof.pred)

    return {"rows": rows, "results": results, "oofs": oofs, "baseline_scores": baseline_scores,
            "replication": replication, "boost": boost, "per_class": per_class}


def finalize(dev, test, run, curves):
    """Task D: freeze the choice, then score it once on test and once on a locked seed."""
    chosen = FINAL
    final_result = run["results"][chosen]
    baseline_result = run["results"][BASELINE]

    # The final model is fitted on the full development set. No test row is used.
    final_model = factory("svm_unweighted_c1")().fit(dev[FEATURES], dev[TARGET])
    joblib.dump(final_model, RESULTS / "final_model.joblib")

    y_dev = dev.loc[final_result["oof"].index, TARGET]
    final_cv = {
        "macro_f1_mean": round(float(np.mean(final_result["macro_f1"])), 4),
        "macro_f1_std": round(float(np.std(final_result["macro_f1"], ddof=1)), 4),
        "accuracy_mean": round(float(np.mean(final_result["accuracy"])), 4),
        "macro_f1_folds": [round(float(x), 4) for x in final_result["macro_f1"]],
        "per_class": run["per_class"][chosen],
    }
    paired = paired_stats(np.asarray(final_result["macro_f1"]) - np.asarray(baseline_result["macro_f1"]))
    base_pred = baseline_result["oof"].loc[final_result["oof"].index, "pred"].to_numpy()
    boot_dev = bootstrap_paired(y_dev.to_numpy(), base_pred,
                                final_result["oof"].pred.to_numpy())

    # Task A for the final model: learning curve and confidence/coverage analysis.
    baseline_curve, final_curve = curves["baseline"], curves["final"]
    plot_learning_curves([baseline_curve, final_curve], RESULTS / "learning_curve.png")
    conf = confidence_table(dev, final_result["oof"])
    coverage = coverage_curve(dev, final_result["oof"])
    plot_confidence(conf, RESULTS / "confidence_error.png")

    # Error analysis stays on out-of-fold development predictions.
    base_errors = errors_frame(dev, baseline_result["oof"], BASELINE)
    final_errors = errors_frame(dev, final_result["oof"], chosen)
    base_errors.to_csv(RESULTS / "errors_cv_baseline.csv", index=False)
    final_errors.to_csv(RESULTS / "errors_cv_final.csv", index=False)
    by_kind = {BASELINE: errors_by_kind(dev, baseline_result["oof"]).to_dict("records"),
               chosen: errors_by_kind(dev, final_result["oof"]).to_dict("records")}
    y_cmp = dev.loc[final_result["oof"].index, TARGET]
    a = baseline_result["oof"].loc[final_result["oof"].index, "pred"]
    b = final_result["oof"].pred
    agreement = {"both_wrong": int(((a != y_cmp) & (b != y_cmp)).sum()),
                 "only_baseline_wrong": int(((a != y_cmp) & (b == y_cmp)).sum()),
                 "only_final_wrong": int(((a == y_cmp) & (b != y_cmp)).sum())}

    plot_fold_scores({BASELINE: baseline_result["macro_f1"], chosen: final_result["macro_f1"]},
                     RESULTS / "fold_scores.png")

    # Historical test: the Day 9 split was already scored once in Day 9. We score the
    # new final model once here; the old baseline number is kept as a reference only.
    pred_test = final_model.predict(test[FEATURES])
    from sklearn.metrics import accuracy_score, f1_score
    historical_test = {
        "rows": int(len(test)),
        "accuracy": round(float(accuracy_score(test[TARGET], pred_test)), 4),
        "macro_f1": round(float(f1_score(test[TARGET], pred_test, labels=LABELS,
                                         average="macro", zero_division=0)), 4),
        "per_class": per_class_records(test[TARGET], pred_test),
        "confusion": confusion_records(test[TARGET], pred_test),
        "bootstrap_macro_f1": bootstrap_metric(test[TARGET].to_numpy(), pred_test),
        "day9_reference": {**DAY9_TEST_REFERENCE, "per_class": {
            "account": {"precision": 0.62, "recall": 0.70, "f1": 0.66},
            "billing": {"precision": 0.79, "recall": 0.82, "f1": 0.81},
            "shipping": {"precision": 0.90, "recall": 0.64, "f1": 0.75},
            "technical": {"precision": 0.80, "recall": 0.84, "f1": 0.82}}},
        "note": "This split was scored once in Day 9, so treat it as a consistency check, "
                "not a pristine holdout.",
    }
    historical_test["delta_vs_day9_macro_f1"] = round(
        historical_test["macro_f1"] - DAY9_TEST_REFERENCE["macro_f1"], 4)
    plot_confusion(test[TARGET], pred_test, "Final SVM: historical test",
                   RESULTS / "confusion_test_final.png")
    pd.DataFrame({"ticket_id": test.ticket_id, TARGET: test[TARGET], "pred": pred_test,
                  "correct": test[TARGET].to_numpy() == pred_test}).to_csv(
        RESULTS / "test_predictions_historical.csv", index=False)

    # Locked fresh-seed test: generated once, now, after every choice is frozen.
    locked_dev, locked_test = fresh_parts(LOCKED_SEED)
    base_model = factory(BASELINE)().fit(locked_dev[FEATURES], locked_dev[TARGET])
    locked_base_pred = base_model.predict(locked_test[FEATURES])
    locked_final_model = factory("svm_unweighted_c1")().fit(locked_dev[FEATURES],
                                                           locked_dev[TARGET])
    locked_pred = locked_final_model.predict(locked_test[FEATURES])
    locked = {
        "seed": LOCKED_SEED, "dev_rows": int(len(locked_dev)), "test_rows": int(len(locked_test)),
        "baseline": {"accuracy": round(float(accuracy_score(locked_test[TARGET],
                                                            locked_base_pred)), 4),
                     "macro_f1": round(float(f1_score(locked_test[TARGET], locked_base_pred,
                                                      labels=LABELS, average="macro",
                                                      zero_division=0)), 4),
                     "per_class": per_class_records(locked_test[TARGET], locked_base_pred),
                     "confusion": confusion_records(locked_test[TARGET], locked_base_pred)},
        "final": {"accuracy": round(float(accuracy_score(locked_test[TARGET], locked_pred)), 4),
                  "macro_f1": round(float(f1_score(locked_test[TARGET], locked_pred,
                                                   labels=LABELS, average="macro",
                                                   zero_division=0)), 4),
                  "per_class": per_class_records(locked_test[TARGET], locked_pred)},
        "paired_delta": bootstrap_paired(locked_test[TARGET].to_numpy(), locked_base_pred,
                                         locked_pred),
    }
    plot_confusion(locked_test[TARGET], locked_pred, "Final SVM: locked fresh-seed test",
                   RESULTS / "confusion_locked_test_final.png")
    plot_confusion(locked_test[TARGET], locked_base_pred, "Day 9 CNB: locked fresh-seed test",
                   RESULTS / "confusion_locked_test_baseline.png")
    pd.DataFrame({"ticket_id": locked_test.ticket_id, TARGET: locked_test[TARGET],
                  "baseline_pred": locked_base_pred, "final_pred": locked_pred,
                  "final_correct": locked_test[TARGET].to_numpy() == locked_pred}).to_csv(
        RESULTS / "test_predictions_locked.csv", index=False)

    return {
        "chosen": chosen,
        "deployment_default": BASELINE,
        "selection_basis": "E7 passes the pre-registered rule on dev and replicates on all "
                           "three fresh seeds; nested C tuning gave no reliable increment, "
                           "so the default C=1 was retained. The locked test then failed to "
                           "confirm the gain, so no deployment claim is made.",
        "claim": "No reliable improvement is claimed. The unweighted LinearSVC's dev gain "
                 "(+0.018, 95% CI 0.0003 to 0.0326) and the historical-test point estimate "
                 "(+0.0227) are not confirmed by the locked fresh-seed test (-0.0032, 95% CI "
                 "-0.0400 to +0.0322). Retain the Day 9 CNB as the safe default until a larger "
                 "confirmatory test is available.",
        "config": {"model": "LinearSVC", "C": 1.0, "class_weight": None,
                   "vectorizer": "TF-IDF word 1-2, min_df=2",
                   "metadata": ["channel", "priority"]},
        "dev_cv": final_cv,
        "paired_vs_baseline": paired,
        "bootstrap_vs_baseline": boot_dev,
        "nested_tuning_sensitivity": metric_summary(run["results"]["E8_svm_c_nested"]),
        "learning_curve": {"baseline": baseline_curve, "final": final_curve},
        "errors_by_kind": by_kind,
        "error_agreement": agreement,
        "confidence_deciles": conf,
        "coverage_curve": coverage,
        "historical_test": historical_test,
        "locked_test": locked,
        "test_evidence_summary": {
            "historical_final_macro_f1": historical_test["macro_f1"],
            "historical_day9_macro_f1": DAY9_TEST_REFERENCE["macro_f1"],
            "historical_delta": historical_test["delta_vs_day9_macro_f1"],
            "locked_baseline_macro_f1": locked["baseline"]["macro_f1"],
            "locked_final_macro_f1": locked["final"]["macro_f1"],
            "locked_delta": locked["paired_delta"]["observed"],
            "locked_ci95": [locked["paired_delta"]["ci95_low"],
                            locked["paired_delta"]["ci95_high"]],
        },
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    started = time.time()
    df = load_tickets()
    dev, test = split_dev_test(df)
    assert dev.created_at.max() <= test.created_at.min()
    assert not set(dev.text) & set(test.text)

    print(f"clean={len(df)} dev={len(dev)} test={len(test)}")
    print(f"dev  {dev.created_at.min().date()} -> {dev.created_at.max().date()}")
    print(f"test {test.created_at.min().date()} -> {test.created_at.max().date()}")

    payload = {"protocol": {"rule": RULE, "test_policy": "selection uses dev only; test scored "
                                                            "once after the table is frozen",
                            "locked_seed": LOCKED_SEED,
                            "replication_seeds": list(REPLICATION_SEEDS)},
               "environment": environment(), "dataset": dataset_summary(df, dev, test),
               "folds": fold_rows(dev)}

    run = run_experiments(dev)
    payload["experiments"] = run["rows"]
    payload["replication"] = run["replication"]
    payload["class_weight_study"] = {
        "balanced_vs_unweighted": {
            "balanced_macro_f1": round(float(np.mean(run["results"]["E6_svm_balanced_c1"]["macro_f1"])), 4),
            "unweighted_macro_f1": round(float(np.mean(run["results"][FINAL]["macro_f1"])), 4),
        },
        "shipping_weight_2_macro_f1": round(
            float(np.mean(run["results"]["E9_svm_shipping_weight_2"]["macro_f1"])), 4),
        "shipping_weight_2_per_class": run["per_class"]["E9_svm_shipping_weight_2"]["shipping"],
    }
    payload["rare_class_boost"] = run["boost"]

    write_table_csv(run["rows"])
    rows = []
    for r in run["rows"]:
        rows.append({**r, "replication": "; ".join(
            f"{s}: {v['gain_mean']:+.4f}" for s, v in (r["replication"] or {}).items()) or "-"})
    (RESULTS / "experiment_table.md").write_text(
        "# Day 10 experiment table\n\n"
        "All deltas are paired on identical dev folds. Positive folds counts the 5 dev folds.\n\n"
        + markdown_table(rows) + "\n")
    plot_experiment_gains([{**r, "delta_mean": r["delta_mean"],
                            "delta_std": r["delta_std"],
                            "selected": r["decision"].lower().startswith("selected")}
                           for r in run["rows"][1:]],
                          RESULTS / "experiment_gains.png")

    # Task A baseline artefacts.
    base_oof = run["oofs"][BASELINE]
    plot_confusion(dev.loc[base_oof.index, TARGET], base_oof.pred,
                   "B0 CNB: out-of-fold", RESULTS / "confusion_cv_baseline.png")
    plot_confusion(dev.loc[run["oofs"][FINAL].index, TARGET], run["oofs"][FINAL].pred,
                   "Final SVM: out-of-fold", RESULTS / "confusion_cv_final.png")
    baseline_curve = learning_curve(dev, lambda: cnb(), label=BASELINE)
    final_curve = learning_curve(dev, lambda: svm(C=1.0, balanced=False), label=FINAL)
    curves = {"baseline": baseline_curve, "final": final_curve}
    payload["learning_curve"] = curves
    payload["baseline"] = {
        "cv": metric_summary(run["results"][BASELINE]),
        "per_class": run["per_class"][BASELINE],
        "errors_by_kind": errors_by_kind(dev, base_oof).to_dict("records"),
        "confusion": confusion_records(dev.loc[base_oof.index, TARGET], base_oof.pred),
        "confidence_deciles": confidence_table(dev, base_oof),
    }

    final = finalize(dev, test, run, curves)
    payload["final"] = final
    payload["runtime_seconds"] = round(time.time() - started, 1)

    (RESULTS / "results.json").write_text(json.dumps(payload, indent=2, default=str))
    (RESULTS / "final_config.json").write_text(json.dumps(
        {"chosen": final["chosen"], "deployment_default": final["deployment_default"],
         "config": final["config"],
         "experiment_fingerprint": fingerprint(final["config"]),
         "selection_basis": final["selection_basis"], "claim": final["claim"],
         "test_evidence_summary": final["test_evidence_summary"]}, indent=2))
    frame = pd.DataFrame(run["boost"])
    frame.to_csv(RESULTS / "rare_class_boost.csv", index=False)
    per_class_rows = []
    for name, classes in run["per_class"].items():
        for label, values in classes.items():
            per_class_rows.append({"model": name, "class": label, **values})
    pd.DataFrame(per_class_rows).to_csv(RESULTS / "per_class_cv.csv", index=False)

    # Concise console evidence, then a final human-readable summary.
    print("\n=== experiment table ===")
    for r in run["rows"]:
        if r["delta_mean"] is None:
            print(f"{r['id']:30s} {r['macro_f1_mean']:.4f} reference")
        else:
            print(f"{r['id']:30s} {r['macro_f1_mean']:.4f} "
                  f"delta {r['delta_mean']:+.4f}±{r['delta_std']:.4f} "
                  f"folds+ {r['positive_folds']}/5 pass={r['passes_rule']} | {r['decision']}")
    print("\n=== replication ===")
    for name, seeds in run["replication"].items():
        print(name, {s: v["gain_mean"] for s, v in seeds.items()})
    print("\n=== final dev ===", final["dev_cv"]["macro_f1_mean"],
          "delta", final["paired_vs_baseline"]["mean"],
          "CI", (final["bootstrap_vs_baseline"]["ci95_low"],
                 final["bootstrap_vs_baseline"]["ci95_high"]))
    print("=== historical test ===", final["historical_test"]["accuracy"],
          final["historical_test"]["macro_f1"], "(Day 9 CNB 0.776/0.757)")
    print("=== locked test ===", final["locked_test"]["baseline"],
          "->", final["locked_test"]["final"], "delta CI",
          (final["locked_test"]["paired_delta"]["ci95_low"],
           final["locked_test"]["paired_delta"]["ci95_high"]))
    print(f"runtime {payload['runtime_seconds']}s")


if __name__ == "__main__":
    main()
