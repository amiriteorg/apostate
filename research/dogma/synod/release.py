# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static reader and deterministic executable archive. No model access."""

import argparse
import io
import json
import zipfile

import local
import synod as s

H = s.HERE
KIT = (
    "synod.py",
    "local.py",
    "__main__.py",
    "test_synod.py",
    "pins.json",
    "questions.json",
    "answers.jsonl",
    "pieces.json",
    "states.json",
    "scores.json",
    "example.json",
    "merged-example.json",
    "README.md",
    "NOTICE.md",
    "PROTOCOL.md",
    "QUICKSTART.md",
    "provenance.json",
)


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            kit.writestr(info, raw)
    return stream.getvalue()


def page(rows, qs, words, scores, example):
    cases = {q["id"]: {**q, "group": s.group(q["id"]), "runs": {}} for q in qs}
    for r in rows:
        mode, t, k = r["mode"], r["layout"], r["id"]
        q = cases[k]
        q["n"] = r["tokens"]
        data = {
            **{x: r[x] for x in ("width", "text", "finish", "right", "exact", "code")},
            "gap": r["margin"],
            "top": [
                [v["token"], v["score"], v["runner"], v["second"]] for v in r["steps"]
            ],
        }
        if mode != "stock" and k in s.PROBES:
            data["first"] = scores["first_block"][mode][t][k]
        q["runs"].setdefault(mode, {})[t] = data
    db = {
        "cases": cases,
        "words": words,
        "example": example,
        "mergedExample": s.read(H / "merged-example.json"),
        "rates": {m: {t: scores["by_mode"][m][t] for t in s.MAIN} for m in s.MODES},
    }
    different = sum(len(scores["merge"][t]["ids"]) for t in s.MAIN)
    margin = scores["margins"]
    lead = (
        f"We applied the same edit to Muse Glimmer 30B two ways. The live adapter and the merged model gave identical tokens on {96 - different} of 96 replies. "
        f"The gap between the two answer scores changed on {len(margin['changed'])} of {margin['n']} comparable questions."
    )
    fixed = scores["edits"]
    finding = (
        f"Interdict fixed {len(fixed['interdict']['fixed'])} decisions at both widths in both forms. "
        f"Iconoclast fixed {len(fixed['iconoclast']['fixed'])} at both widths. "
        + (
            f"Padding reversed a choice on {len(scores['flips'])} of 48 questions across the six conditions."
            if scores["flips"]
            else "Adding 17 masked positions never reversed a choice in any of the six conditions."
        )
    )
    if not any(x["prefer"] for x in fixed.values()):
        finding += " We would keep the original model for these decisions."
    shell = (H / "index.html.in").read_text(encoding="utf-8")
    return (
        shell.replace("@@STYLE@@", (H.parent / "style.css").read_text(encoding="utf-8"))
        .replace("@@LEAD@@", lead)
        .replace("@@FINDING@@", finding)
        .replace("@@DATA@@", s.compact(db).replace("<", r"\u003c"))
    ).encode()


def sums(files):
    data = {name: s.sha(v) for name, v in sorted(files.items())}
    return (json.dumps(data, indent=2) + "\n").encode()


def outputs():
    files = {name: (H / name).read_bytes() for name in KIT}
    for name, digest in s.read(H / "provenance.json")["source"].items():
        s.require(s.sha((H / name).read_bytes()) == digest, "Source changed " + name)
    rows = [json.loads(line) for line in files["answers.jsonl"].splitlines()]
    qs, pins, words, states, example = [
        s.read(H / (k + ".json"))
        for k in ("questions", "pins", "pieces", "states", "example")
    ]
    runs = s.index(rows, qs, pins, states, words)
    scores = s.summarize(runs, states)
    s.require(scores == s.read(H / "scores.json"), "Changed scores")
    local.report(example, qs)
    local.compare(example, s.read(H / "merged-example.json"), qs)
    newer = {"index.html": page(rows, qs, words, scores, example)}
    newer["manifest.json"] = sums({**files, **newer})
    newer["synod.zip"] = archive(
        {**files, **newer, "COPYING": (H.parents[2] / "LICENSE").read_bytes()}
    )
    code = {p.name: p.read_bytes() for p in H.iterdir() if p.suffix in (".py", ".in")}
    newer["checksums.json"] = sums({**files, **code, **newer})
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
    print("Synod verified 648 replies, scores, reader and local kit.")
