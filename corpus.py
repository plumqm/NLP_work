"""AFQMC. Keep only the first occurrence of each unordered pair."""

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

SEED = 2026


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def read(name):
    return json.loads(Path("data/" + name + ".json").read_text(encoding="utf8"))


def prepare():
    seen = {}
    stats = {}

    def clean(name):
        out = []
        duplicates = conflicts = 0
        for line in Path(f"data/{name}.json").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            a, b = ("".join(row[k].split()) for k in ("sentence1", "sentence2"))
            y = int(row["label"])
            assert a and b and y in (0, 1)
            key = tuple(sorted((a, b)))
            if key in seen:
                duplicates += 1
                conflicts += int(seen[key] != y)
                continue
            seen[key] = y
            out.append((a, b, y))
        stats[name] = {
            "kept": len(out),
            "duplicates": duplicates,
            "conflicts": conflicts,
        }
        return out

    def split(rows, n):
        return train_test_split(
            rows, test_size=n, stratify=[r[2] for r in rows], random_state=SEED
        )

    train, val = split(clean("train"), 3000)
    _, test = split(clean("dev"), 500)
    for name, rows in [("fit", train), ("valid", val), ("holdout", test)]:
        dump("data/" + name + ".json", rows)
        stats[name] = {"size": len(rows), "positive": sum(r[2] for r in rows)}
    dump("results/split.json", stats)
    print(stats)


if __name__ == "__main__":
    prepare()
