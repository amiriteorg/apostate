# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader and executable ZIP from saved observations."""

import argparse
import hashlib
import io
import json
import zipfile

import choir as s

H = s.HERE
SOURCE = (
    "answers.jsonl",
    "opening.jsonl",
    "states.json",
    "meta.json",
    "pins.json",
    "questions.json",
)
CODE = ("choir.py", "__main__.py", "local.py", "test_choir.py")
DOCS = ("README.md", "PROTOCOL.md", "OPENING.md", "QUICKSTART.md", "NOTICE.md")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            kit.writestr(info, raw)
    return stream.getvalue()


def summary(row):
    return {
        "text": row["text"],
        "code": row["code"],
        "finish": row["finish"],
        "pad": row["pad"],
        "slot": row["slot"],
        "rows": row["rows"],
        "top": [
            [
                v["id"],
                v["piece"],
                v["score"],
                v["next_id"],
                v["next_piece"],
                v["next_score"],
                v["ties"],
            ]
            for v in row["top"]
        ],
    }


def page(main, extra, results, questions):
    cases = {q["id"]: {**q, "runs": {}} for q in questions}
    width = {key: [None] * 33 for key in ("default", "math")}
    starts = {}
    for row in main + extra:
        key = row["layout"]
        if key == "force":
            starts[row["force"], row["pad"]] = row["text"]
        elif key == "sweep":
            width[row["backend"]][row["pad"]] = summary(row)
        else:
            case = cases[row["id"]]
            case["length"] = row["width"] - row["pad"]
            case["group"] = row["group"]
            if row["backend"] == "math":
                key = "math_" + key
            case["runs"][key] = summary(row)
    data = {
        "cases": cases,
        "width": width,
        "force": [
            [t, starts[i, 0], starts[i, 20]] for i, t in ((58, "["), (1183, '["'))
        ],
        "results": {
            k: {"n": results[k]["n"], "together": results[k]["together"]}
            for k in ("old", "new")
        },
    }
    shell = (H / "index.html.in").read_text(encoding="utf-8")
    n = results["new"]["together"]["reversed"]
    changed = sum(results[k]["neighbours"]["changes"] for k in ("old", "new"))
    lead = (
        f"{len(n)} of the 32 new questions reversed."
        if n
        else "None of the 32 new questions reversed."
    )
    finding = (
        lead
        + f" Changing the neighbouring rows at fixed width changed {changed} of 96 replies. This was one CPU, one BF16 checkpoint and one family of prompts."
    )
    opener = {
        True: "The first token determined which choice followed at both widths. This test covers one question.",
        False: "The two opening tokens did not reliably separate the choices at both widths.",
        None: "A control failed to reproduce. We cannot interpret this intervention.",
    }[results["opening"]["predictions"]["opener"]]
    return (
        shell.replace("@@STYLE@@", (H.parent / "style.css").read_text(encoding="utf-8"))
        .replace("@@DATA@@", s.compact(data).replace("<", r"\u003c"))
        .replace("@@FINDING@@", finding)
        .replace("@@OPENER@@", opener)
    ).encode()


def outputs():
    main, extra = [s.lines(H / k) for k in SOURCE[:2]]
    states, meta, pins, questions = [s.read(H / k) for k in SOURCE[2:]]
    for file, h in pins["files"].items():
        s.require(sha((H / file).read_bytes()) == h, "Changed " + file)
    for name, key in (("opening.py", "source"), ("OPENING.md", "protocol")):
        s.require(
            sha((H / name).read_bytes()) == meta["opening"][key], "Changed " + name
        )
    scores = s.analyze(main, extra, states, meta, pins, questions)
    s.require(s.read(H / "scores.json") == scores, "Changed scores")
    files = {k: (H / k).read_bytes() for k in SOURCE + CODE + DOCS + ("scores.json",)}
    files["COPYING"] = (H.parents[2] / "LICENSE").read_bytes()
    newer = {"index.html": page(main, extra, scores, questions)}

    def sums(items):
        return (
            json.dumps({k: sha(items[k]) for k in sorted(items)}, indent=2) + "\n"
        ).encode()

    newer["manifest.json"] = sums(
        {k: v for k, v in {**files, **newer}.items() if k != "COPYING"}
    )
    newer["choir.zip"] = archive({**files, **newer})
    scripts = {
        p.name: p.read_bytes() for p in H.iterdir() if p.suffix in (".py", ".in")
    }
    newer["checksums.json"] = sums(
        {k: v for k, v in {**files, **scripts, **newer}.items() if k != "COPYING"}
    )
    return newer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, raw in outputs().items():
        if args.write:
            (H / name).write_bytes(raw)
        else:
            s.require((H / name).read_bytes() == raw, "Rebuild " + name)
    s.verify()
    print("Choir verified 530 replies, both studies, the reader and local kit.")
