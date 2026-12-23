"""Reproduce post-hoc diagnostics from the fixed holdout predictions."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "data/holdout.json").read_text())
labels = np.array([r[2] for r in rows])
metrics = json.loads((ROOT / "results/final.json").read_text())
preds = {
    name: np.array(json.loads((ROOT / f"data/{name}_predictions.json").read_text()))
    >= m["threshold"]
    for name, m in metrics.items()
}

high = []
for i, (a, b, y) in enumerate(rows):
    if y == 0 and len(set(a) & set(b)) / len(set(a) | set(b)) >= 0.5:
        high.append(i)

rng = np.random.default_rng(2026)
differences = {"accuracy": [], "positive_f1": []}
for _ in range(2000):
    idx = rng.integers(0, len(labels), len(labels))
    yy = labels[idx]
    differences["accuracy"].append(
        float((preds["qwen"][idx] == yy).mean() - (preds["siamese"][idx] == yy).mean())
    )
    differences["positive_f1"].append(
        float(
            f1_score(yy, preds["qwen"][idx], zero_division=0)
            - f1_score(yy, preds["siamese"][idx], zero_division=0)
        )
    )

report = {
    "high_overlap_negative_count": len(high),
    "high_overlap_negative_errors": {
        name: int(sum(pred[high])) for name, pred in preds.items()
    },
    "macro_f1": {
        name: float(f1_score(labels, pred, average="macro"))
        for name, pred in preds.items()
    },
    "paired_bootstrap_qwen_minus_siamese_95pct": {
        name: [float(x) for x in np.quantile(values, [0.025, 0.975])]
        for name, values in differences.items()
    },
    "bootstrap_seed": 2026,
    "bootstrap_replicates": 2000,
}
(ROOT / "results/test_diagnostics.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
