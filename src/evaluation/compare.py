"""Paired difference in accuracy with a bootstrap over images, not questions."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read(path, limit=None):
    result = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if limit and len(result) >= limit:
            break
        row = json.loads(line)
        if row["id"] in result:
            raise ValueError("duplicate id")
        result[row["id"]] = row
    return result


def compare(before, after, *, limit=None):
    a, b = read(before, limit), read(after, limit)
    if not a or a.keys() != b.keys():
        raise ValueError("different or empty sample sets")
    groups = defaultdict(list)
    for k in a:
        if a[k]["image"] != b[k]["image"] or a[k]["solution"] != b[k]["solution"]:
            raise ValueError("unmatched example " + k)
        groups[a[k]["image"]].append(b[k]["correct"] - a[k]["correct"])
    items = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(42)
    vals = []
    for _ in range(2000):
        diff, n = zip(*rng.choices(items, k=len(items)))
        vals.append(100 * sum(diff) / sum(n))
    vals.sort()
    print(f"{len(a)} questions on {len(groups)} images")
    for key, rows in [("before", a), ("after", b)]:
        print(
            key,
            "accuracy {:.2f}%, tool calls {:.2f}%".format(
                100 * sum(x["correct"] for x in rows.values()) / len(rows),
                100 * sum(bool(x["tool"]) for x in rows.values()) / len(rows),
            ),
        )
    print(
        f"change {100 * sum(x[0] for x in items) / len(a):.2f} pp, paired bootstrap 95% CI [{vals[49]:.2f}, {vals[1949]:.2f}]"
    )
    return {
        "n": len(a),
        "images": len(groups),
        "change_pp": 100 * sum(x[0] for x in items) / len(a),
        "ci95_pp": [vals[49], vals[1949]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    a = p.parse_args()
    compare(a.before, a.after)
