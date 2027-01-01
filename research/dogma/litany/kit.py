# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader and a deterministic Python archive."""

import argparse
import io
import math
import zipfile

import bench
import litany as l
import lookup
import measure
import search
import verify
from litany import HERE, check

import archive

KIT = [
    "litany.py",
    "freeze.py",
    "run.py",
    "measure.py",
    "verify.py",
    "bench.py",
    "__main__.py",
    "test_litany.py",
    "test_search.py",
    "audit.py",
    "retrieval.py",
    "search.py",
    "lookup.py",
    "archive.py",
    "vectors.py",
    "PROTOCOL.md",
    "RETRIEVAL.md",
    "TRANSFER.md",
    "README.md",
    "NOTICE.md",
    "QUICKSTART.md",
    "questions.jsonl",
    "inputs.json",
    "pins.json",
    "answers.jsonl",
    "reviews.json",
    "pieces.json",
    "scores.json",
    "vectors.jsonl",
    "retrieval.jsonl",
    "retrieval.json",
    "transfer-vectors.jsonl",
    "transfer.jsonl",
    "transfer.json",
    "example.jsonl",
]


def hashes(files):
    return (
        l.c.compact({k: l.sha(v) for k, v in sorted(files.items())}) + "\n"
    ).encode()


def package(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return stream.getvalue()


def page(rows, models, searches, transfer):
    """Reuse the same record across people, layouts and models."""
    cases = {}
    records = {}
    for q in l.panel():
        form, key = q["id"].split("/", 1)
        group = key.rsplit("/", 1)[0]
        cases[key] = [q["target"], q["expected"]]
        records.setdefault(group, {})[form] = q["prompt"].splitlines()[3:5]
    answers = {m: {} for m in l.MODELS}
    for x in rows:
        mass = [math.exp(v - x["log_z"]) for v in x["logits"]]
        other = max(0, 1 - sum(mass))
        scores = [round(10000 * p) for p in [*mass, other]]
        answers[x["model"]][x["id"]] = [x["reply"] or [x["status"], x["text"]], *scores]
    report = {}
    for m, v in models.items():
        scores = {
            k: [
                a["right"],
                a["signed_right"],
                a["invented"],
                len(a["complete"]),
                a["unresolved"],
            ]
            for k, a in v["formats"].items()
        }
        report[m] = {
            "formats": scores,
            "range": [v["worst"], v["best"]],
            "always": len(v["coverage"]["always"]),
            "signed": len(v["coverage"]["signed_always"]),
            "both": sum(
                "/0/" in k and k.replace("/0/", "/1/") in v["coverage"]["signed_always"]
                for k in v["coverage"]["signed_always"]
            ),
            "counts": [
                sum(
                    x["reply"] == code and x["model"] == m and x["form"] in l.CELLS
                    for x in rows
                )
                for code in l.c.CODES
            ],
            "pairs": {
                k: [len(a["flips"]), len(a["unresolved"])]
                for k, a in v["pairs"].items()
            },
        }
    trials = {m: {} for m in searches["encoders"]}
    for x in l.lines("transfer.jsonl"):
        trials[x["encoder"]][x["target"]] = [x[k] for k in archive.RULES]
    payload = {
        "raw": {
            x["model"] + "/" + x["id"]: x["text"]
            for x in rows
            if x["text"] != x["reply"]
        },
        "models": l.c.LABELS,
        "report": report,
        "cases": cases,
        "slips": records,
        "answers": answers,
        "topics": {key: [v[0], v[1].split()] for key, v in l.CASES.items()},
        "pairs": measure.contrasts(),
        "guide": l.c.GUIDE,
        "search": searches["encoders"],
        "workspace": archive.collection(),
        "transfer": transfer["encoders"],
        "trials": trials,
    }
    src = (HERE / "index.html.in").read_text(encoding="utf-8")
    return (
        src.replace(
            "@@STYLE@@", (HERE.parent / "style.css").read_text(encoding="utf-8")
        )
        .replace("@@DATA@@", l.c.compact(payload).replace("<", r"\u003c"))
        .encode()
    )


def build():
    files = {k: (HERE / k).read_bytes() for k in KIT}
    for k in ("collect.py", "credo.py", "score.py"):
        files[k] = (l.CREDO / k).read_bytes()
    files["COPYING"] = (HERE.parents[2] / "LICENSE").read_bytes()
    rows = l.lines("answers.jsonl")
    summary = verify.evaluate(
        rows, verify.read("pieces.json"), verify.read("reviews.json")
    )
    check(summary == verify.read("scores.json"), "Changed report")
    exported = {
        "index.html": page(rows, summary["models"], search.verify(), lookup.verify())
    }
    for m in ("muse", "qwen"):
        demo = [
            {k: x[k] for k in ("id", "prompt_sha", "text", "finish")}
            for x in rows
            if x["model"] == m and x["case_id"].startswith("hall/")
        ]
        bench.score(bench.select(), demo)
        exported[m + ".jsonl"] = "".join(l.c.compact(x) + "\n" for x in demo).encode()
    exported["workspaces.txt"] = "".join(
        t + "\n" for k, t in archive.collection().items() if k.startswith("doc/")
    ).encode()
    exported["manifest.json"] = hashes({**files, **exported})
    exported["litany.zip"] = package({**files, **exported})
    code = {
        v.name: v.read_bytes() for v in HERE.iterdir() if v.suffix in (".py", ".in")
    }
    exported["checksums.json"] = hashes(
        {**{k: v for k, v in files.items() if k in KIT}, **code, **exported}
    )
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, value in build().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            check((HERE / name).read_bytes() == value, "Rebuild " + name)
    verify.verify()
    print(
        "Litany verified 2,880 replies, 864 embeddings and 1,248 retrieval decisions."
    )
