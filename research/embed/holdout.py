# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check two frozen cutoff policies against a fresh bilingual collection."""

import argparse
import json
from pathlib import Path

from concordance import cutoff
from records import HERE, digest
from transfer import transfer
from verify import METHODS, load, summary


def compare(training, data):
    docs = transfer()
    n = len(docs)
    if (
        data["catalog"] != digest(docs)
        or data["encoder"] != training["encoder"]
        or set(data["runs"]) != set(METHODS)
    ):
        raise ValueError("Check the collection, encoder and methods.")
    result = {}
    for key in METHODS:
        rows = data["runs"][key]
        base = summary(rows, cutoff(training, None, key), n)
        by_lang = {}
        for i, k in enumerate(("en", "zh")):
            t = cutoff(training, k, key)
            tuned = summary(rows, t, n)
            group = set(range(i * n, (i + 1) * n))
            before = group.intersection(base["both"])
            after = group.intersection(tuned["both"])
            by_lang[k] = {
                "cutoff": t,
                "first": base[k],
                "global": len(before),
                "separate": len(after),
                "gained": sorted(after - before),
                "lost": sorted(before - after),
            }
        result[key] = by_lang
    changes = [r["separate"] - r["global"] for r in result["embed"].values()]
    result["switch"] = min(changes) >= 0 and sum(changes) > 0
    return result


def generate(base, out, threads):
    import torch

    from concordance import Concordance
    from train import ranks, scores

    if out.exists() or out.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new file outside the encoder directory.")
    training, _ = load()
    model = Concordance(base, threads)
    rows = transfer()
    q = model.encode([r[k] for k in ("en", "zh") for r in rows], queries=True)
    d = model.encode([r["text"] for r in rows])
    torch.set_num_threads(1)
    data = {
        "catalog": digest(rows),
        "encoder": training["encoder"],
        "runs": {k: ranks(scores(k, q, d, model.weight)) for k in METHODS},
    }
    data["summary"] = compare(training, data)
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return data


def verify(path=HERE / "holdout.json"):
    training, _ = load()
    data = json.loads(path.read_bytes())
    if data["summary"] != compare(training, data):
        raise ValueError("Different scores or thresholds.")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    if bool(a.encoder) != bool(a.output):
        p.error("Use --encoder and --output together to create a fresh run.")
    if a.threads < 1:
        p.error("Use at least one thread.")
    data = generate(a.encoder, a.output, a.threads) if a.encoder else verify()
    for k in METHODS:
        for lang, r in data["summary"][k].items():
            print(
                k,
                lang,
                "first",
                r["first"],
                "global",
                r["global"],
                "separate",
                r["separate"],
                "gained",
                len(r["gained"]),
                "lost",
                len(r["lost"]),
            )
    print("Switch default", data["summary"]["switch"])
