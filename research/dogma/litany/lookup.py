# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local workspace lookup, checks and export for the independent archive test."""

import argparse
import json
import math
import sys
from pathlib import Path

import litany as l
import vectors
from litany import check

import archive


def export(source, write=False):
    raw = [
        json.loads(line)
        for tag in ("local", "q8")
        for line in (source / ("transfer-" + tag + ".jsonl")).read_bytes().splitlines()
    ]
    matrix = sorted(raw, key=lambda v: (v["encoder"], v["id"]))
    decisions = archive.evaluate(matrix)
    summary = archive.summarize(decisions)
    for name, value in (
        ("transfer-vectors.jsonl", matrix),
        ("transfer.jsonl", decisions),
        ("transfer.json", summary),
    ):
        payload = (
            "".join(l.c.compact(x) + "\n" for x in value)
            if name.endswith(".jsonl")
            else l.c.compact(value) + "\n"
        ).encode()
        if write:
            with (l.HERE / name).open("xb") as f:
                f.write(payload)
        else:
            check(payload == l.read(name), "Different " + name)


def verify():
    rows = l.lines("transfer.jsonl")
    matrix = l.lines("transfer-vectors.jsonl")
    for x, y in zip(rows, archive.evaluate(matrix), strict=True):
        check(
            x.keys() == y.keys()
            and all(
                abs(x[k] - v) < 1e-12 if type(v) is float else x[k] == v
                for k, v in y.items()
            ),
            "Changed workspace ranking",
        )
    result = archive.summarize(rows)
    check(result == json.loads(l.read("transfer.json")), "Changed workspace scores")
    return result


def audit():
    # Rebuild all 32-way decisions directly by dot product, without archive.rank.
    bank = {}
    for r in l.lines("transfer-vectors.jsonl"):
        v = r["vector"]
        z = math.sqrt(sum(t * t for t in v))
        bank[r["encoder"], r["id"]] = [t / z for t in v]
    for r in l.lines("transfer.jsonl"):
        m = r["encoder"]
        k = r["target"]
        query = bank[m, "query/" + k]
        alt = bank[m, "query/" + k[:-1] + str(3 - int(k[-1]))]
        documents = {
            name[4:]: v
            for (model, name), v in bank.items()
            if name.startswith("doc/") and model == m
        }
        raw, diff = {}, {}
        for key, d in documents.items():
            raw[key] = sum(x * y for x, y in zip(query, d, strict=True))
            diff[key] = sum((x - y) * z for x, y, z in zip(query, alt, d, strict=True))
        near = sorted(raw, key=lambda x: (-raw[x], x))
        check(
            len(near) == 32 and r["position"] == near.index(k) + 1,
            "Different initial ranking",
        )
        for rule, ids, score in (
            ("ordinary", near, raw),
            ("global", near, diff),
            ("shortlist", near[:4], diff),
        ):
            a, b = sorted(ids, key=lambda x, s=score: (-s[x], x))[:2]
            check(
                r[rule] == a and abs(score[a] - score[b] - r[rule + "_margin"]) < 1e-12,
                "Different archive result",
            )


def demo(index, encoder):
    rows = [r for r in l.lines("transfer.jsonl") if r["encoder"] == encoder]
    r = rows[index - 1]
    bank = archive.collection()
    print("Query     ", r["query"])
    print("Opposite  ", r["opposite"])
    print("Target    ", bank["doc/" + r["target"]])
    for key in archive.RULES:
        print(
            key.ljust(10),
            bank["doc/" + r[key]],
            "·",
            "tie"
            if r[key + "_margin"] <= 1e-6
            else "correct"
            if r[key + "_right"]
            else "wrong",
        )


def lookup(args):
    if args.demo is not None:
        check(
            all(
                x is None
                for x in (
                    args.records,
                    args.query,
                    args.opposite,
                    args.model,
                    args.limit,
                    args.index,
                )
            ),
            "Use --demo on its own or with --encoder",
        )
        demo(args.demo, args.encoder or "qwen")
        return
    check(
        args.records and args.query and args.opposite and not args.encoder,
        "Supply a text file, query and --opposite",
    )
    lines = args.records.read_text(encoding="utf-8").splitlines()
    numbers = [i for i, line in enumerate(lines, 1) if line.strip()]
    docs = [lines[i - 1].strip() for i in numbers]
    limit = args.limit if args.limit is not None else min(4, len(docs))
    check(
        2 <= limit <= len(docs)
        and args.query.strip()
        and args.opposite.strip()
        and args.query.strip() != args.opposite.strip(),
        "Use different queries and a shortlist of at least two records",
    )
    model = args.model or vectors.NAME
    available = {
        m["name"]: m for m in vectors.api("tags")["models"] if not m.get("remote_host")
    }
    check(model in available, "Install the embedding model in local Ollama first")
    stored = None
    if args.index:
        digest = available[model].get("digest")
        check(digest, "Cannot identify the installed embedding model")
        key = l.c.digest([model, digest, docs])
        if args.index.exists():
            body = json.loads(args.index.read_bytes())
            check(
                body["key"] == key,
                "Different records or embedding model. Choose a new --index path.",
            )
            stored = body["vectors"]
            check(
                len(stored) == len(docs) and body["sha"] == l.c.digest(stored),
                "Damaged index",
            )

    def embed(texts):
        v = []
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            rows = vectors.api(
                "embed", {"model": model, "input": batch, "truncate": False}
            )["embeddings"]
            check(
                len(rows) == len(batch)
                and all(0 < math.hypot(*row) < math.inf for row in rows),
                "Invalid embedding response",
            )
            v.extend(rows)
        return v

    prefix = vectors.PREFIX if model == vectors.NAME else ""
    q, alt = embed([prefix + args.query, prefix + args.opposite])
    matrix = stored if stored is not None else embed(docs)
    check(
        len(q) == len(alt)
        and all(len(v) == len(q) and 0 < math.hypot(*v) < math.inf for v in matrix),
        "Incompatible document vectors",
    )
    groups, base, diff = archive.rank(q, alt, dict(enumerate(matrix)), limit)
    if args.index and stored is None:
        payload = l.c.compact(
            {"key": key, "vectors": matrix, "sha": l.c.digest(matrix)}
        )
        with args.index.open("xb") as file:
            file.write(payload.encode())
        print("Saved", len(matrix), "document vectors", file=sys.stderr)
    elif args.index:
        print("Reused", len(matrix), "document vectors", file=sys.stderr)
    for rule in ("ordinary", "shortlist"):
        a, b = groups[rule][:2]
        scores = base if rule == "ordinary" else diff
        label = "tie" if scores[a] - scores[b] <= 1e-6 else "first"
        print(
            rule,
            label,
            l.c.compact(docs[a]),
            "line",
            numbers[a],
            "margin",
            round(scores[a] - scores[b], 6),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.source:
        export(args.source, args.write)
    data = verify()
    audit()
    print(data["predictions"])
    for model, x in data["encoders"].items():
        print(model, x)
