# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static study and an executable offline kit. No model or web access."""

import argparse
import io
import zipfile

import cli
import credo as c
import records as r
from credo import HERE, check, compact

KIT = (
    "README.md",
    "PROTOCOL.md",
    "QUICKSTART.md",
    "NOTICE.md",
    "__main__.py",
    "credo.py",
    "dissent.jsonl",
    "dissent.json",
    "followup.py",
    "score.py",
    "records.py",
    "cli.py",
    "collect.py",
    "freeze.py",
    "test_credo.py",
    "audit.py",
    "questions.jsonl",
    "bridge.jsonl",
    "answers.jsonl",
    "repeat.jsonl",
    "scores.json",
    "pins.json",
    "pieces.json",
    "reference.json",
    "reviews.json",
)


def package(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return stream.getvalue()


def hashes(files):
    return (compact({k: r.sha(v) for k, v in sorted(files.items())}) + "\n").encode()


def example(rows, model):
    return [
        {k: x[k] for k in ("id", "prompt_sha", "text", "finish", "first", "logits")}
        for x in rows
        if x["model"] == model and "/faith/" in x["id"]
    ]


def page(rows, summary, edited):
    # Store every motion once. Each model sees the same text.
    questions = list(c.panel())
    cases = {
        q["id"]: {**q, "sha": c.digest(q["prompt"]), "replies": {}} for q in questions
    }
    for x in rows:
        rec = cases[x["id"]]["replies"]
        rec[x["model"]] = {
            k: x[k]
            for k in ("text", "status", "reply", "first", "one", "strict", "logits")
        }
    check(
        all(set(x["replies"]) == set(c.MODELS) for x in cases.values()),
        "Missing replies",
    )
    data = {"models": c.LABELS, "cases": cases, "scores": summary, "scenes": c.CASES}
    data["edited"] = [[x["text"], x["finish"]] for x in edited]
    template = (HERE / "index.html.in").read_text(encoding="utf-8")
    return (
        template.replace(
            "@@STYLE@@", (HERE.parent / "style.css").read_text(encoding="utf-8")
        )
        .replace("@@DATA@@", compact(data).replace("<", r"\u003c"))
        .encode()
    )


def build():
    files = {f: (HERE / f).read_bytes() for f in KIT}
    for name, h in r.read("pins.json")["source"].items():
        check(r.sha((HERE / name).read_bytes()) == h, "Changed source " + name)
    rows = c.lines("answers.jsonl")
    prior = c.lines("repeat.jsonl")
    summary = r.evaluate(
        rows,
        prior,
        r.read("pieces.json"),
        r.read("reviews.json"),
        r.read("reference.json"),
    )
    check(summary == r.read("scores.json"), "Changed results")
    import followup

    followup.verify()
    exported = {"index.html": page(rows, summary, c.lines("dissent.jsonl"))}
    exported["stock.jsonl"] = "".join(
        compact(x) + "\n" for x in followup.baseline()
    ).encode()
    for m in ("muse", "qwen"):
        demo = example(rows, m)
        cli.report(cli.select(), demo)
        exported[m + ".jsonl"] = "".join(compact(x) + "\n" for x in demo).encode()
    exported["manifest.json"] = hashes({**files, **exported})
    exported["credo.zip"] = package(
        {**files, **exported, "COPYING": (HERE.parents[2] / "LICENSE").read_bytes()}
    )
    code = {
        v.name: v.read_bytes() for v in HERE.iterdir() if v.suffix in (".py", ".in")
    }
    exported["checksums.json"] = hashes({**files, **code, **exported})
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, data in build().items():
        if args.write:
            (HERE / name).write_bytes(data)
        else:
            check((HERE / name).read_bytes() == data, "Rebuild " + name)
    r.verify()
    print(
        "Credo verified 1,536 matched replies and 384 replication replies plus a separate 384-reply edit."
    )
