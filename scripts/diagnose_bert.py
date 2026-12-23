"""Validation-only training diagnostic; never reads the held-out test set."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from corpus import SEED, read
from experiment import score
from neural import build, logits, predict


def main():
    fit, val = read("fit"), read("valid")
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net, encode, lr = build("bert", fit)
    lr = float(os.getenv("BERT_DIAG_LR", lr))
    epochs = int(os.getenv("BERT_DIAG_EPOCHS", "12"))
    patience = int(os.getenv("BERT_DIAG_PATIENCE", "0"))
    output = Path(os.getenv("BERT_DIAG_OUTPUT", "results/bert_diagnostic.json"))
    checkpoint = os.getenv("BERT_DIAG_CHECKPOINT")
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    x = encode(fit)
    v = tuple(t.to(device) for t in encode(val))
    y = torch.tensor([r[2] for r in fit])
    vy = torch.tensor([r[2] for r in val], device=device)
    records = []
    best_f1 = -1.0
    best_epoch = 0
    config = {
        "device": device,
        "torch_version": str(torch.__version__),
        "seed": SEED,
        "learning_rate": lr,
        "planned_epochs": epochs,
        "patience": patience,
    }
    for epoch in range(1, epochs + 1):
        net.train()
        loss_sum = 0.0
        for idx in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            out = logits(net, [t[idx].to(device) for t in x])
            loss = nn.functional.cross_entropy(out, y[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            vloss = 0.0
            offset = 0
            for batch in zip(*(a.split(128) for a in v)):
                n = len(batch[0])
                vloss += nn.functional.cross_entropy(
                    logits(net, batch), vy[offset : offset + n]
                ).item() * n
                offset += n
            probabilities = predict(net, v)
        m = score([r[2] for r in val], probabilities)
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / len(fit),
            "valid_loss": vloss / len(val),
            "score_quantiles": np.quantile(probabilities, [0, .1, .5, .9, 1]).tolist(),
            **m,
        }
        records.append(record)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_epoch = epoch
            if checkpoint:
                torch.save(
                    {"weights": net.state_dict(), "validation": m, "config": config},
                    checkpoint,
                )
        early_stop = bool(patience and epoch - best_epoch >= patience)
        stop_reason = "early_stop" if early_stop else "epoch_limit" if epoch == epochs else None
        print(json.dumps(record, ensure_ascii=False), flush=True)
        output.write_text(
            json.dumps(
                {**config, "best_epoch": best_epoch, "stop_reason": stop_reason, "epochs": records},
                indent=2,
            ) + "\n"
        )
        if early_stop:
            break


if __name__ == "__main__":
    main()
