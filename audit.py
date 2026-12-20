"""Validation only. Character overlap is a diagnostic, not a semantic label."""

import numpy as np

from compare import infer
from corpus import dump, read


def overlap(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


if __name__ == "__main__":
    fit = read("fit")
    val = read("valid")
    assert not {tuple(sorted(r[:2])) for r in fit} & {tuple(sorted(r[:2])) for r in val}
    y = np.array([r[2] for r in val])
    j = np.array([overlap(a, b) for a, b, _ in val])
    masks = {
        "high_overlap_negative": (y == 0) & (j >= 0.5),
        "low_overlap_positive": (y == 1) & (j < 0.25),
    }
    report = {}
    for model in ("tfidf", "siamese", "bert"):
        p, t = infer(model, val)
        pred = p >= t
        report[model] = {}
        for group, mask in masks.items():
            ids = np.where(mask & (pred != y))[0]
            report[model][group] = {"n": int(mask.sum()), "errors": len(ids)}
            dump(
                "data/" + model + "_" + group + ".json",
                [val[i] + [float(p[i])] for i in ids],
            )
    print(report)
    dump("results/diagnostics.json", report)
