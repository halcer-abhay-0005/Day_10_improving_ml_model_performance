"""Model factories. Every factory returns a fresh, untrained pipeline.

All preprocessing is fitted inside the pipeline, so no statistic from validation
or test rows can leak into training.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def word_vectorizer(min_df=2, **kwargs):
    """The Day 9 reference text representation: 1-2 word grams."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, **kwargs)


def word_char_vectorizer():
    """Word grams plus character 3-5 grams, the Day 9 typo hypothesis."""
    return FeatureUnion([
        ("word", word_vectorizer()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
    ])


def build(clf, vectorizer=None, metadata=True):
    """One shared preprocessing recipe around a classifier."""
    steps = [("text", vectorizer or word_vectorizer(), "text")]
    if metadata:
        steps.append(("meta", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), ["channel", "priority"]))
    return Pipeline([("pre", ColumnTransformer(steps)), ("clf", clf)])


def majority():
    return DummyClassifier(strategy="most_frequent")


def cnb(alpha=1.0, min_df=2, metadata=True, vectorizer=None):
    """Day 9's chosen baseline: Complement Naive Bayes on TF-IDF."""
    return build(ComplementNB(alpha=alpha), vectorizer or word_vectorizer(min_df=min_df),
                 metadata=metadata)


def logreg(C=1.0, balanced=True):
    """Day 9 used balanced logistic regression; C is a Day 10 tuning factor."""
    return build(LogisticRegression(
        C=C, max_iter=3000, class_weight="balanced" if balanced else None,
        random_state=RANDOM_STATE))


def svm(C=1.0, balanced=False, shipping_weight=None, metadata=True):
    """Linear SVM. Day 10's final model is the unweighted, default-C variant.

    `shipping_weight` exists only to test the cost-sensitive class-weight hypothesis.
    """
    if shipping_weight is not None:
        class_weight = {"account": 1.0, "billing": 1.0, "shipping": shipping_weight,
                        "technical": 1.0}
    else:
        class_weight = "balanced" if balanced else None
    return build(LinearSVC(C=C, class_weight=class_weight, max_iter=20000,
                           random_state=RANDOM_STATE), metadata=metadata)


# Factories used by the experiment runner. Keep them named so the table is readable.
BASELINE = "B0_cnb"
FINAL = "E7_svm_unweighted_c1"


def factory(name):
    """Return a fresh estimator factory for a named fixed configuration."""
    table = {
        "majority": majority,
        "B0_cnb": cnb,
        "E7_svm_unweighted_c1": lambda: svm(C=1.0, balanced=False),
        "cnb": cnb,
        "cnb_min_df1": lambda: cnb(min_df=1),
        "cnb_word_char": lambda: cnb(vectorizer=word_char_vectorizer()),
        "cnb_text_only": lambda: cnb(metadata=False),
        "logreg_balanced_c1": lambda: logreg(C=1.0, balanced=True),
        "svm_balanced_c1": lambda: svm(C=1.0, balanced=True),
        "svm_unweighted_c1": lambda: svm(C=1.0, balanced=False),
        "svm_shipping_weight_2": lambda: svm(C=1.0, shipping_weight=2.0),
    }
    return table[name]
