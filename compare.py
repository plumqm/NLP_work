"""Interactive demo and final evaluation. No threshold selection here."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from corpus import dump, read
from experiment import score, tfidf

NAMES = ("tfidf", "svm", "siamese", "bert", "qwen")


def prompt(a, b):
    return (
        "判断以下两个金融问句的用户意图是否一致。仅主题相同、业务操作不同或询问条件不同都判为0。"
        "意图相同只输出1，否则只输出0。\n问句甲：" + a + "\n问句乙：" + b
    )


def qwen(rows):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load("models/qwen")
    labels = []
    for i, (a, b, _) in enumerate(rows):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt(a, b)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = generate(
            model, tok, prompt=text, max_tokens=4, sampler=make_sampler(temp=0)
        ).strip()
        if answer not in ("0", "1"):
            raise ValueError(f"第{i + 1}条输出不符合格式 {answer!r}")
        labels.append(int(answer))
    return labels, 0.5


def infer(name, rows):
    if name == "qwen":
        return qwen(rows)
    threshold = json.loads(Path(f"results/{name}_valid.json").read_text())["threshold"]
    fit = read("fit")
    if name == "tfidf":
        return tfidf(rows, fit), threshold
    if name == "svm":
        import joblib
        from scipy.sparse import hstack

        v, clf = joblib.load("models/svm.joblib")
        X = v.transform([s for row in rows for s in row[:2]])
        Z = hstack([abs(X[0::2] - X[1::2]), X[0::2].multiply(X[1::2])]).tocsr()
        return clf.decision_function(Z), threshold
    import torch

    from neural import build, predict

    net, encode, _ = build(name, fit, training=False)
    net.load_state_dict(
        torch.load(f"models/{name}.pt", map_location="cpu", weights_only=True)
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return predict(net.to(device), tuple(t.to(device) for t in encode(rows))), threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", nargs=2)
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=NAMES, default=NAMES[:4])
    args = parser.parse_args()
    if args.final:
        rows = read("holdout")
    else:
        a, b = ["".join(s.split()) for s in args.pair]
        if not a or not b:
            parser.error("问句不能为空")
        rows = [(a, b, None)]
    results = {}
    for name in args.methods:
        start = perf_counter()
        probs, t = infer(name, rows)
        if args.final:
            results[name] = score([r[2] for r in rows], probs, t)
            results[name]["elapsed_seconds"] = round(perf_counter() - start, 2)
            dump(f"data/{name}_predictions.json", list(map(float, probs)))
            print(name, results[name], flush=True)
        else:
            print(
                name,
                "相同意图" if probs[0] >= t else "不同意图",
                f"输出值 {probs[0]:.4f}  判定阈值 {t:.4f}",
            )
    if args.final:
        dump("results/final.json", results)
