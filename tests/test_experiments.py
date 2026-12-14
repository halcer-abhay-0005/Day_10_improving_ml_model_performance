"""Tests for the Day 10 experiment protocol and code.

Fast tests use a smaller synthetic draw; protocol tests use the frozen Day 9 file.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from data import FEATURES, LABELS, TARGET, clean, load_tickets, make_tickets, split_dev_test
from experiments import (_macro_f1, bootstrap_paired, cross_validate, folds, nested_cv,
                         paired_stats, passes_rule, per_class_records)
from models import factory, svm


@pytest.fixture(scope="module")
def small_parts():
    return split_dev_test(clean(make_tickets(n=700, seed=7)))


@pytest.fixture(scope="module")
def full_parts():
    return split_dev_test(load_tickets())


def test_data_is_reproducible():
    pd.testing.assert_frame_equal(make_tickets(n=500, seed=11), make_tickets(n=500, seed=11))


def test_clean_removes_duplicates_and_missing_labels():
    c = clean(make_tickets())
    assert c[TARGET].notna().all()
    assert not c.text.duplicated().any()
    assert c.created_at.is_monotonic_increasing


def test_split_is_chronological_and_shares_no_text(full_parts):
    dev, test = full_parts
    assert dev.created_at.max() <= test.created_at.min()
    assert not set(dev.text) & set(test.text)


def test_folds_are_identical_and_never_train_on_the_future(full_parts):
    dev, _ = full_parts
    a, b = folds(dev), folds(dev)
    for (tr1, va1), (tr2, va2) in zip(a, b):
        assert (tr1 == tr2).all() and (va1 == va2).all()
        assert tr1.max() < va1.min()


def test_cross_validate_covers_each_validation_row_once(small_parts):
    dev, _ = small_parts
    result = cross_validate(lambda: factory("cnb")(), dev)
    assert result["oof"].index.is_unique
    assert len(result["oof"]) == sum(len(va) for _, va in folds(dev))
    assert result["oof"].confidence.between(0, 1).all()


def test_nested_cv_chooses_from_grid_and_returns_oof(small_parts):
    dev, _ = small_parts
    result = nested_cv(dev, lambda c: svm(C=c, balanced=False), (0.1, 1.0), "LinearSVC C")
    assert set(result["chosen"]) <= {0.1, 1.0}
    assert len(result["chosen"]) == 5
    assert result["oof"].index.is_unique
    assert len(result["oof"]) == sum(len(va) for _, va in folds(dev))


def test_selection_rule_requires_consistency_and_replication():
    good = paired_stats([0.02, 0.03, 0.01, 0.02, 0.02])
    assert passes_rule(good, [0.01, 0.02, 0.005])[0]
    assert not passes_rule(good, [0.01, -0.001, 0.005])[0]
    noisy = paired_stats([0.05, -0.04, 0.03, -0.02, 0.01])
    assert not passes_rule(noisy, [0.01, 0.02])[0]


def test_bootstrap_is_deterministic_and_brackets_observed():
    y = np.array(["account", "billing", "shipping", "technical"] * 25)
    ref = np.array(["account"] * 100)
    new = np.array((["account", "billing", "shipping", "technical"] * 25))
    a = bootstrap_paired(y, ref, new, reps=200, seed=5)
    b = bootstrap_paired(y, ref, new, reps=200, seed=5)
    assert a == b
    assert a["ci95_low"] <= a["observed"] <= a["ci95_high"]
    assert a["observed"] > 0


def test_per_class_metrics_cover_every_label():
    y = np.array(["account", "billing", "shipping", "technical"])
    pred = np.array(["account", "billing", "technical", "technical"])
    report = per_class_records(y, pred)
    assert set(report) == set(LABELS)
    assert report["technical"]["support"] == 1
    assert report["shipping"]["recall"] == 0.0
    assert _macro_f1(y, pred) == pytest.approx(
        f1_score(y, pred, labels=LABELS, average="macro"), abs=1e-12)


def test_final_factory_is_default_c_unweighted_linear_svm():
    model = factory("E7_svm_unweighted_c1")()
    clf = model.named_steps["clf"]
    assert clf.get_params()["C"] == 1.0
    assert clf.get_params()["class_weight"] is None
    assert "text" in [name for name, _, _ in model.named_steps["pre"].transformers]


def test_selection_runner_never_receives_the_test_split():
    import inspect

    import run_experiments

    params = list(inspect.signature(run_experiments.run_experiments).parameters)
    assert params == ["dev"]


def test_both_candidates_clearly_beat_majority(small_parts):
    dev, _ = small_parts
    score = lambda name: np.mean(cross_validate(
        lambda: factory(name)(), dev, collect_oof=False)["macro_f1"])
    majority = score("majority")
    assert score("B0_cnb") > majority + 0.3
    assert score("E7_svm_unweighted_c1") > majority + 0.3


def test_features_exclude_diagnostic_id_and_label():
    assert not {"kind", "ticket_id", "created_at", TARGET} & set(FEATURES)
