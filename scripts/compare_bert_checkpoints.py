"""Compare the frozen 3- and 12-epoch models on the same AFQMC pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from corpus import dump, read
from experiment import score
from neural import build, predict
from scripts.evaluate_bert_followup import fresh_dev_pairs


def f1_from_counts(counts):
    _, fp, fn, tp = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(
        2.0 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0
    )


def bootstrap_baseline(confusion, baseline_f1, repeats=20000, seed=2026):
    counts = np.asarray(confusion).ravel()
    size = counts.sum()
    # Drawing confusion categories is equivalent to resampling the saved rows
    # for these statistics, which depend only on the four cell counts.
    samples = np.random.default_rng(seed).multinomial(size, counts / size, size=repeats)
    fixed_difference = f1_from_counts(samples) - baseline_f1
    _, _, fn, tp = samples.T
    same_sample_baseline = 2 * (fn + tp) / (size + fn + tp)
    paired_difference = f1_from_counts(samples) - same_sample_baseline
    return {
        "repeats": repeats,
        "seed": seed,
        "fixed_baseline_95_ci": np.quantile(fixed_difference, [0.025, 0.975]).tolist(),
        "resampled_baseline_95_ci": np.quantile(paired_difference, [0.025, 0.975]).tolist(),
    }


def evaluate(labels, probabilities, threshold):
    metrics = score(labels, probabilities, threshold=threshold)
    metrics["macro_f1"] = float(
        f1_score(labels, probabilities >= threshold, average="macro")
    )
    return metrics


def main():
    fit, valid = read("fit"), read("valid")
    rows = fresh_dev_pairs(fit, valid)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    labels = np.asarray([label for _, _, label in rows])
    counts = json.loads(Path("results/bert_12epoch_fresh_test.json").read_text())
    split_hash = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    if counts["split_sha256"] != split_hash:
        raise ValueError("Dev pairs differ from the published 12-epoch evaluation")
    model, encode, _ = build("bert", fit, training=False)
    model.load_state_dict(torch.load("models/bert.pt", map_location="cpu", weights_only=True))
    model.to(device)
    original_probabilities = predict(model, tuple(tensor.to(device) for tensor in encode(rows)))
    original_validation = json.loads(Path("results/bert_valid.json").read_text())
    original = evaluate(labels, original_probabilities, original_validation["threshold"])
    model_metrics = counts["model"]
    baseline = counts["all_positive_baseline"]
    result = {
        **counts,
        "original_3epoch_eval_device": device,
        "original_3epoch_model": original,
        "original_3epoch_validation": original_validation,
        "f1_difference_12_vs_3": model_metrics["f1"] - original["f1"],
        "bootstrap": bootstrap_baseline(model_metrics["confusion"], baseline["f1"]),
    }
    dump("results/bert_same_sample_comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
