import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)

from corpus import dump, read


def score(y, prob, threshold=None):
    if threshold is None:
        p, r, t = precision_recall_curve(y, prob)
        threshold = float(t[np.argmax((2 * p * r / (p + r + 1e-12))[:-1])])
    pred = np.asarray(prob) >= threshold
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "confusion": confusion_matrix(y, pred).tolist(),
    }


def tfidf(rows, fit):
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
    v.fit([s for a, b, _ in fit for s in (a, b)])
    a, b, _ = zip(*rows)
    return np.asarray(v.transform(a).multiply(v.transform(b)).sum(axis=1)).ravel()


def train(name):
    fit, val = read("fit"), read("valid")
    y = [r[2] for r in val]
    start = time.perf_counter()
    if name == "tfidf":
        metrics = score(y, tfidf(val, fit))
    else:
        from neural import run

        metrics = run(name, fit, val, score)
    metrics["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    dump(f"results/{name}_valid.json", metrics)
    print(name, metrics)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        train(name)
