"""Synthetic support tickets that are deliberately ambiguous, plus cleaning and the dev/test split.

This module is the Day 9 data contract, carried forward unchanged so that Day 10
experiments are compared on exactly the same rows and in exactly the same order.
"""
import pathlib

import numpy as np
import pandas as pd

TARGET = "category"
FEATURES = ["text", "channel", "priority"]  # all known when the ticket is created
LABELS = ["account", "billing", "shipping", "technical"]
PRIORS = {"billing": 0.35, "technical": 0.40, "account": 0.15, "shipping": 0.10}

# Phrases share words across classes on purpose (order, payment, email, page, app).
PHRASES = {
    "billing": ["i was charged twice", "my invoice amount is wrong", "i want a refund for last month",
                "the payment went through but shows unpaid", "my subscription renewed without notice",
                "the discount code was not applied to my order", "please update the card on file",
                "there is an unknown charge on my statement", "i cannot find the receipt in my email"],
    "technical": ["the app crashes when i open it", "i get an error on the checkout page",
                  "the page keeps loading forever", "sync stopped working after the update",
                  "the payment page shows a server error", "notifications are not arriving",
                  "the export button does nothing", "the site times out on login",
                  "search returns no results"],
    "account": ["i forgot my password", "please change the email on my profile",
                "my account is locked", "i did not receive the verification code",
                "i want to delete my account", "someone else logged into my account",
                "i cannot update my username", "please add a teammate to our workspace",
                "my login details are not accepted"],
    "shipping": ["my package has not arrived", "the tracking number does not update",
                 "the courier left it at the wrong address", "my order arrived damaged",
                 "i need to change the delivery address", "the delivery is a week late",
                 "an item was missing from the box", "the order still says processing",
                 "i was sent the wrong size"],
}
VAGUE = ["it is still not working", "can someone look at my order", "this keeps happening",
         "i need help with my last request", "nothing has changed since yesterday",
         "please check my account and get back to me"]
OPENERS = ["", "hi", "hello team", "urgent", "good morning", "hey there"]
CLOSERS = ["", "thanks", "please help", "kind regards", "this is frustrating", "asap please"]
LINKS = ["and also", "but first", "since", "and now", "even though earlier"]

ROOT = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "tickets.csv"


def _typo(word, rng):
    if len(word) < 4:
        return word
    i = rng.integers(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def make_tickets(n=3000, seed=42):
    """`kind` records how each text was built. It is for error analysis only, never a feature."""
    rng = np.random.default_rng(seed)
    pick = lambda xs: xs[rng.integers(len(xs))]
    cats = list(PRIORS)
    start = pd.Timestamp("2025-01-01")
    created = start + pd.to_timedelta(np.sort(rng.uniform(0, 365 * 86400, n)), unit="s")
    rows = []
    for i in range(n):
        cat = rng.choice(cats, p=list(PRIORS.values()))
        r = rng.random()
        kind = "vague" if r < 0.08 else "two_topics" if r < 0.30 else "single_topic"
        body = pick(VAGUE) if kind == "vague" else pick(PHRASES[cat])
        if kind == "two_topics":
            other = pick(PHRASES[pick([c for c in cats if c != cat])])
            parts = [body, other] if rng.random() < 0.5 else [other, body]
            body = f" {pick(LINKS)} ".join(parts)
        words = f"{pick(OPENERS)} {body} {pick(CLOSERS)}".split()
        words = [_typo(w, rng) if rng.random() < 0.06 else w for w in words]
        label = cat
        if rng.random() < 0.03:  # human triage mistakes
            label, kind = pick([c for c in cats if c != cat]), "mislabeled"
        rows.append((i, created[i], pick(["email", "chat", "phone", "web"]),
                     pick(["low", "medium", "high", None]), " ".join(words), label, kind))
    return pd.DataFrame(rows, columns=["ticket_id", "created_at", "channel", "priority",
                                       "text", TARGET, "kind"])


def clean(df):
    """Uses no dataset statistics, so it is safe before splitting. Keeps the earliest duplicate."""
    df = df.dropna(subset=[TARGET]).sort_values("created_at", kind="stable")
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def split_dev_test(df, test_frac=0.15):
    """Newest tickets are the test set. Everything else is for cross-validation."""
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]


def load_tickets(path=DATA_PATH):
    """Load the frozen Day 9 dataset so Day 10 numbers are comparable."""
    return clean(pd.read_csv(path, parse_dates=["created_at"]))


def fresh_parts(seed, n=3000):
    """Generate a data set this project has never selected on, then split it chronologically."""
    return split_dev_test(clean(make_tickets(n=n, seed=seed)))


if __name__ == "__main__":
    make_tickets().to_csv(DATA_PATH, index=False)
    print(f"wrote {DATA_PATH.name}")
