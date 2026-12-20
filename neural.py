import torch
from torch import nn

from corpus import SEED, dump


class Siamese(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 64, padding_idx=0)
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2)
        )

    def forward(self, x):
        ids = x.flatten(0, 1)
        h, _ = self.lstm(self.embed(ids))
        pooled = h.masked_fill((ids == 0).unsqueeze(-1), -1e4).amax(1)
        a, b = pooled.reshape(len(x), 2, -1).unbind(1)
        return self.head(torch.cat([(a - b).abs(), a * b], 1))


def build(name, fit, training=True):
    if name == "siamese":
        vocab = {
            c: i + 2
            for i, c in enumerate(sorted(set("".join(a + b for a, b, _ in fit))))
        }

        def encode(rows):
            return (
                torch.tensor(
                    [
                        [
                            [vocab.get(c, 1) for c in s[:32]]
                            + [0] * max(0, 32 - len(s))
                            for s in (a, b)
                        ]
                        for a, b, _ in rows
                    ]
                ),
            )

        return Siamese(len(vocab) + 2), encode, 0.003
    assert name == "bert"
    from transformers import BertForSequenceClassification, BertTokenizerFast

    tok = BertTokenizerFast.from_pretrained("models/bert")

    def encode(rows):
        a, b, _ = zip(*rows)
        x = tok(
            list(a),
            list(b),
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        return x.input_ids, x.attention_mask, x.token_type_ids

    if not training:
        from transformers import BertConfig

        return (
            BertForSequenceClassification(BertConfig.from_pretrained("models/bert")),
            encode,
            5e-5,
        )
    return BertForSequenceClassification.from_pretrained("models/bert"), encode, 5e-5


def logits(net, x):
    out = net(*x)
    return out if isinstance(out, torch.Tensor) else out.logits


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat(
        [
            logits(net, batch).softmax(-1)[:, 1].cpu()
            for batch in zip(*(a.split(128) for a in x))
        ]
    ).numpy()


def run(name, fit, val, score):
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net, encode, lr = build(name, fit)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    x = encode(fit)
    v = tuple(t.to(device) for t in encode(val))
    y = torch.tensor([r[2] for r in fit])
    best = {"f1": -1}
    print(name, device, len(fit), flush=True)
    for epoch in range(1, 4):
        net.train()
        for idx in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            out = logits(net, [t[idx].to(device) for t in x])
            loss = nn.functional.cross_entropy(out, y[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        m = score([r[2] for r in val], predict(net, v))
        m.update(epoch=epoch, device=device)
        print(m, flush=True)
        if m["f1"] > best["f1"]:
            best = m
            torch.save(net.state_dict(), f"models/{name}.pt")
            dump(f"results/{name}_valid.json", best)
    return best
