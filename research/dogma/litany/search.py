# SPDX-License-Identifier: AGPL-3.0-or-later
"""Publish and audit a complete local retrieval experiment."""

import argparse
import json
import math
from pathlib import Path

import litany as l
from litany import check

import retrieval as r


def export(source, write):
    raw = [
        json.loads(line)
        for tag in ("local", "q8")
        for line in (source / (tag + ".jsonl")).read_bytes().splitlines()
    ]
    vectors = sorted(raw, key=lambda v: (v["encoder"], v["id"]))
    results = r.compare(vectors)
    summary = r.summarize(results)
    for file, value in (
        ("vectors.jsonl", vectors),
        ("retrieval.jsonl", results),
        ("retrieval.json", summary),
    ):
        payload = (
            "".join(l.c.compact(x) + "\n" for x in value)
            if file.endswith(".jsonl")
            else l.c.compact(value) + "\n"
        ).encode()
        if write:
            with (l.HERE / file).open("xb") as f:
                f.write(payload)
        else:
            check(payload == l.read(file), "Different " + file)
    return summary


def verify():
    ranking = l.lines("retrieval.jsonl")
    rebuilt = r.compare(l.lines("vectors.jsonl"))
    for left, right in zip(ranking, rebuilt, strict=True):
        check(
            left.keys() == right.keys()
            and all(
                (type(left[k]) is float and abs(left[k] - v) < 1e-12)
                if type(v) is float
                else left[k] == v
                for k, v in right.items()
            ),
            "Different similarity or rank",
        )
    out = r.summarize(rebuilt)
    check(out == json.loads(l.read("retrieval.json")), "Different retrieval report")
    return out


def audit():
    """Rebuild the two searches independently from the raw questions and vectors."""
    vectors = {}
    questions = l.lines("questions.jsonl")
    docs = {q["id"][:-2]: "\n".join(q["prompt"].split("\n")[1:5]) for q in questions}
    for v in l.lines("vectors.jsonl"):
        check(docs[v["id"]] == v["text"], "Incorrect vector source")
        norm = math.sqrt(sum(t * t for t in v["vector"]))
        vectors[v["encoder"], v["id"]] = [x / norm for x in v["vector"]]
    check(len(vectors) == 672, "Incomplete corpus")
    seen = set()
    for x in l.lines("retrieval.jsonl"):
        m, style, q = x["encoder"], x["archive"], x["query"]
        tag = (m, style, q)
        check(tag not in seen and style in ("prose", "fields"), "Repeated search")
        seen.add(tag)
        layout, case, turn = q.split("/")
        check(layout in l.CELLS, "Unexpected query")
        ids = [f"{case}/{i}" for i in [int(turn), 1 - int(turn)]]
        a, b = [vectors[m, layout + "/" + i] for i in ids]
        u, v = [vectors[m, style + "/" + i] for i in ids]
        check(
            [style + "/" + i for i in ids] == [x["match"], x["opposite"]],
            "Wrong archives",
        )
        raw = sum(i * (j - k) for i, j, k in zip(a, u, v, strict=True))
        paired = sum((i - j) * (k - n) for i, j, k, n in zip(a, b, u, v, strict=True))
        for name, value in (("margin", raw), ("difference", paired)):
            check(abs(x[name] - value) < 1e-12, "Incorrect signed margin")
            result = "tie" if abs(value) <= 1e-6 else "win" if value > 0 else "loss"
            check(x["raw" if name == "margin" else "paired"] == result, "Wrong winner")
    check(len(seen) == 1152, "Incomplete searches")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        export(args.source, args.write)
    data = verify()
    audit()
    print("Verified 672 vectors and 1,152 decisions.")
    for m, s in data["encoders"].items():
        print(m, s["all"])
    print(data["predictions"], data["retained"], data["matched"])
