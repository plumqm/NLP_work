"""Evaluate the validation-selected checkpoint on the unused AFQMC dev pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from corpus import dump, read
from experiment import score
from neural import build, predict


def fresh_dev_pairs(fit, valid):
    seen = {
        tuple(sorted((first, second)))
        for rows in (fit, valid, read("holdout"))
        for first, second, _ in rows
    }
    rows = []
    with Path("data/dev.json").open(encoding="utf8") as source:
        for line in source:
            entry = json.loads(line)
            first = "".join(entry["sentence1"].split())
            second = "".join(entry["sentence2"].split())
            key = tuple(sorted((first, second)))
            if key not in seen:
                rows.append((first, second, int(entry["label"])))
                seen.add(key)
    if len(rows) != 3816:
        raise ValueError(f"Expected 3816 unused dev pairs, got {len(rows)}")
    return rows


def main():
    config_log = json.loads(Path("results/bert_12epoch_validation.json").read_text())
    epochs = config_log["epochs"]
    if len(epochs) != 12 or config_log["learning_rate"] != 5e-5:
        raise ValueError("The fixed 12-epoch training run must finish before evaluation")
    checkpoint = torch.load("models/bert_12epoch.pt", map_location="cpu", weights_only=True)
    validation = checkpoint["validation"]
    best = max(epochs, key=lambda epoch: epoch["f1"])
    if any(best[key] != value for key, value in validation.items()):
        raise ValueError("Checkpoint does not match the validation selection")
    fit, valid = read("fit"), read("valid")
    rows = fresh_dev_pairs(fit, valid)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, encode, _ = build("bert", fit, training=False)
    model.load_state_dict(checkpoint["weights"])
    model.to(device)
    probabilities = predict(model, tuple(tensor.to(device) for tensor in encode(rows)))
    labels = np.asarray([label for _, _, label in rows])
    threshold = validation["threshold"]
    model_metrics = score(labels, probabilities, threshold=threshold)
    model_metrics["macro_f1"] = float(
        f1_score(labels, probabilities >= threshold, average="macro")
    )
    all_positive = np.ones_like(labels)
    baseline = score(labels, all_positive, threshold=0.5)
    del baseline["threshold"]
    baseline["macro_f1"] = float(f1_score(labels, all_positive, average="macro"))
    result = {
        "source": "Unused AFQMC official dev pairs, excluding train, validation and original holdout by unordered pair",
        "size": len(rows),
        "positive": int(labels.sum()),
        "split_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        "device": device,
        "training_config": checkpoint["config"],
        "selected_validation": {"epoch": best["epoch"], **validation},
        "model": model_metrics,
        "all_positive_baseline": baseline,
        "positive_f1_difference": model_metrics["f1"] - baseline["f1"],
    }
    dump("results/bert_12epoch_fresh_test.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
