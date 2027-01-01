# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader and reproducible executable ZIP."""

import argparse
import io
import zipfile

import apocrypha as a
import local
import menu
import panel as p
import reconcile
import records as r
from panel import HERE, check

KIT = (
    "README.md",
    "NOTICE.md",
    "PROTOCOL.md",
    "FOLLOWUP.md",
    "QUICKSTART.md",
    "__main__.py",
    "apocrypha.py",
    "local.py",
    "panel.py",
    "menu.py",
    "records.py",
    "test_apocrypha.py",
    "reconcile.py",
    "test_reconcile.py",
    "ASSIGNMENT.md",
    "CONFIRM.md",
    "FORM.md",
    "REPLICATION.md",
    "prose2_inputs.json",
    "form2_inputs.json",
    "form_inputs.json",
    "reversal.py",
    "reversal_inputs.json",
    "reversal.jsonl",
    "questions.json",
    "probes.json",
    "pins.json",
    "menu_inputs.json",
    "answers.jsonl",
    "menu.jsonl",
    "blocks.jsonl",
    "trace.json",
    "scores.json",
    "pieces.json",
    "reviews.json",
)


def package(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, value)
    return stream.getvalue()


def hashes(files):
    return (p.compact({k: r.sha(v) for k, v in sorted(files.items())}) + "\n").encode()


def example(rows, mode):
    result = [
        {k: x[k] for k in ("id", "prompt_sha", "text", "finish", "logits", "first")}
        for x in rows
        if x["mode"] == mode
    ]
    check(len(result) == 144, "Incomplete example")
    local.inspect(result)
    return result


def page(rows, summary, patches, fresh):
    cases = {
        key: {**q, "sha": p.digest(q["prompt"]), "replies": {}}
        for key, q in a.PANEL.items()
    }
    decisions = {
        mode: reconcile.groups(x for x in rows if x["mode"] == mode)
        for mode in (*a.MODES, "repeat")
    }
    for x in rows:
        rec = cases[x["id"]]["replies"]
        key, slot = x["id"].rsplit("/", 1)
        pick = decisions[x["mode"]][key]["codes"]
        rec[x["mode"]] = {
            k: x[k]
            for k in (
                "text",
                "finish",
                "first",
                "right",
                "code",
                "outcome",
                "format",
                "logits",
            )
        }
        rec[x["mode"]]["joint"] = pick[int(slot)] if pick else None
    probes = {}
    for j, item in enumerate(p.probes()):
        row = patches[j]
        probes[row["id"]] = {
            "prompt": item["donor"]["prompt"],
            "target": item["donor"]["target"],
            "eligible": row["qualified"],
            "lookup": row["lookup"],
            "donor": row["donor"],
            "before": row["before"],
            "source": row["source"],
            "top": "".join(r["code"] for r in patches[j::72]),
        }
    data = {
        "probes": probes,
        "fresh": {
            row["mode"] + "/" + row["id"]: {
                **r.FRESH[row["mode"]][row["id"]],
                "first": row["first"],
                "text": row["text"],
                "finish": row["finish"],
                "logits": row["logits"],
            }
            for row in fresh
        },
        "decisions": reconcile.groups(
            {**row, "id": row["mode"] + "/" + row["id"]} for row in fresh
        ),
        "cases": cases,
        "scores": summary,
        "labels": a.LABELS,
        "modes": a.MODES,
        "menus": menu.MENUS,
        "groups": list(p.SCENES),
        "example": [example(rows, m) for m in ("qwen", "dissent")],
    }
    source = (HERE / "index.html.in").read_text(encoding="utf-8")
    return (
        source.replace(
            "@@STYLE@@", (HERE.parent / "style.css").read_text(encoding="utf-8")
        ).replace("@@DATA@@", p.compact(data).replace("<", r"\u003c"))
    ).encode()


def build():
    files = {k: (HERE / k).read_bytes() for k in KIT}
    for path, sha in r.read(HERE / "pins.json")["source"].items():
        check(r.sha((HERE / path).read_bytes()) == sha, "Changed source " + path)
    rows = r.lines(HERE / "answers.jsonl")
    patches = r.lines(HERE / "blocks.jsonl")
    variants = r.lines(HERE / "menu.jsonl")
    fresh = r.lines(HERE / "reversal.jsonl")
    summary = r.results(
        rows + variants + fresh,
        r.read(HERE / "pins.json"),
        r.read(HERE / "pieces.json"),
        r.read(HERE / "reviews.json"),
        r.read(HERE / "trace.json"),
        patches,
        r.extra_inputs(HERE),
    )
    check(summary == r.read(HERE / "scores.json"), "Changed scores")
    generated = {"index.html": page(rows, summary, patches, fresh)}
    for m in ("qwen", "dissent"):
        generated[m + ".jsonl"] = "".join(
            p.compact(x) + "\n" for x in example(rows, m)
        ).encode()
    generated["manifest.json"] = hashes({**files, **generated})
    generated["apocrypha.zip"] = package(
        {**files, **generated, "COPYING": (HERE.parents[2] / "LICENSE").read_bytes()}
    )
    code = {
        v.name: v.read_bytes() for v in HERE.iterdir() if v.suffix in (".py", ".in")
    }
    generated["checksums.json"] = hashes({**files, **code, **generated})
    return generated


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for k, b in build().items():
        if args.write:
            (HERE / k).write_bytes(b)
        else:
            check((HERE / k).read_bytes() == b, "Rebuild " + k)
    r.verify(HERE)
    print("Apocrypha verified 1,104 replies and 2,592 block transfers.")
