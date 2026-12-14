"""Diagnostics: learning curves, confusion matrices, confidence and error analysis.

Everything here uses development rows only. The test set is never passed in.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from data import LABELS, TARGET
from experiments import _macro_f1, folds

COLORS = {"B0_cnb": "#1f77b4", "E7_svm_unweighted_c1": "#d62728"}


def learning_curve(dev, factory, fractions=(0.2, 0.4, 0.6, 0.8, 1.0), label=""):
    """Train and validation macro-F1 as the available history grows.

    Each outer training block is truncated to its earliest `fraction` of rows, so
    the curve respects time order instead of shuffling.
    """
    records = []
    for frac in fractions:
        train_scores, val_scores, sizes = [], [], []
        for tr, va in folds(dev):
            n = max(40, int(len(tr) * frac))
            part = dev.iloc[tr[:n]]
            val = dev.iloc[va]
            model = factory().fit(part, part[TARGET])
            train_scores.append(_macro_f1(part[TARGET].to_numpy(), model.predict(part)))
            val_scores.append(_macro_f1(val[TARGET].to_numpy(), model.predict(val)))
            sizes.append(n)
        records.append({"fraction": frac, "train_rows": int(np.mean(sizes)),
                        "train_mean": round(float(np.mean(train_scores)), 4),
                        "train_std": round(float(np.std(train_scores, ddof=1)), 4),
                        "val_mean": round(float(np.mean(val_scores)), 4),
                        "val_std": round(float(np.std(val_scores, ddof=1)), 4)})
    return {"label": label, "points": records}


def plot_learning_curves(curves, path):
    """One panel per model: training score and validation score against history size."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 4.0),
                             squeeze=False)
    for ax, curve in zip(axes[0], curves):
        pts = pd.DataFrame(curve["points"])
        color = COLORS.get(curve["label"], "#333333")
        ax.plot(pts.train_rows, pts.train_mean, "--o", color=color, label="training")
        ax.fill_between(pts.train_rows, pts.train_mean - pts.train_std,
                        pts.train_mean + pts.train_std, color=color, alpha=0.15)
        ax.plot(pts.train_rows, pts.val_mean, "-s", color=color, label="validation")
        ax.fill_between(pts.train_rows, pts.val_mean - pts.val_std,
                        pts.val_mean + pts.val_std, color=color, alpha=0.10)
        ax.set_title(curve["label"])
        ax.set_xlabel("training rows (earliest history)")
        ax.set_ylabel("macro-F1")
        ax.set_ylim(0.35, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, pred, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, labels=LABELS, cmap="Blues",
                                            ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fold_scores(scores_by_name, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    k = np.arange(1, 6)
    for name, scores in scores_by_name.items():
        ax.plot(k, scores, "-o", label=name, color=COLORS.get(name, "#666666"))
    ax.set_xticks(k)
    ax.set_xlabel("development fold (expanding window)")
    ax.set_ylabel("macro-F1")
    ax.set_title("Per-fold macro-F1: baseline vs final")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_experiment_gains(rows, path):
    rows = list(rows)
    labels = [r["id"] for r in rows]
    means = np.array([r["delta_mean"] for r in rows])
    stds = np.array([r["delta_std"] for r in rows])
    colors = ["#2ca02c" if r.get("selected") else "#bbbbbb" for r in rows]
    fig, ax = plt.subplots(figsize=(8.8, max(3.4, 0.38 * len(rows))))
    y = np.arange(len(rows))
    ax.barh(y, means, xerr=stds, color=colors, edgecolor="#444444", alpha=0.9,
            error_kw={"elinewidth": 1, "capsize": 3})
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("paired dev macro-F1 gain vs one-factor parent (mean ± fold std)")
    ax.set_title("Experiments: green = selected; grey = not adopted")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def errors_frame(dev, oof, name):
    """Wrong development predictions, with the generator-only `kind` column attached."""
    joined = dev.loc[oof.index, ["ticket_id", "kind", TARGET, "text"]].join(oof)
    wrong = joined[joined[TARGET] != joined.pred].copy()
    wrong.insert(0, "model", name)
    return wrong[["model", "ticket_id", "kind", TARGET, "pred", "confidence", "text"]]


def errors_by_kind(dev, oof):
    joined = dev.loc[oof.index, ["kind", TARGET]].join(oof[["pred"]])
    wrong = (joined[TARGET] != joined.pred)
    table = joined.assign(wrong=wrong).groupby("kind").wrong.agg(["sum", "count"])
    table["rate"] = (table["sum"] / table["count"]).round(3)
    return table.reset_index().rename(columns={"sum": "errors", "count": "tickets"})


def confidence_table(dev, oof, bins=10):
    """Error rate by confidence decile; low confidence should carry more errors."""
    joined = dev.loc[oof.index, [TARGET]].join(oof[["pred", "confidence"]])
    joined["wrong"] = (joined[TARGET] != joined.pred).astype(int)
    order = joined.sort_values("confidence").reset_index(drop=True)
    size = max(1, int(np.ceil(len(order) / bins)))
    chunks = [order.iloc[i:i + size] for i in range(0, len(order), size)]
    rows = []
    for i, chunk in enumerate(chunks, start=1):
        rows.append({"decile": i, "tickets": int(len(chunk)),
                     "mean_confidence": round(float(chunk.confidence.mean()), 4),
                     "error_rate": round(float(chunk.wrong.mean()), 4)})
    return rows


def coverage_curve(dev, oof, steps=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """If the most confident share is auto-routed, what error rate remains?"""
    joined = dev.loc[oof.index, [TARGET]].join(oof[["pred", "confidence"]])
    joined["wrong"] = (joined[TARGET] != joined.pred).astype(int)
    joined = joined.sort_values("confidence", ascending=False)
    rows = []
    for coverage in steps:
        n = max(1, int(round(len(joined) * coverage)))
        part = joined.iloc[:n]
        rows.append({"coverage": coverage, "tickets": n,
                     "auto_route_error_rate": round(float(part.wrong.mean()), 4)})
    return rows


def plot_confidence(rows, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = [r["mean_confidence"] for r in rows]
    y = [r["error_rate"] for r in rows]
    ax.plot(x, y, "-o", color=COLORS["E7_svm_unweighted_c1"])
    ax.set_xlabel("mean SVM decision margin in decile")
    ax.set_ylabel("error rate")
    ax.set_title("Errors concentrate where the final model is least confident")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_records(y_true, pred):
    return {"labels": LABELS,
            "matrix": confusion_matrix(y_true, pred, labels=LABELS).tolist()}
