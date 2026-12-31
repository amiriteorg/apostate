# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check evidence, prepare the blind pass or rebuild Veil. Standard Python 3.11+."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import design
import frames
import kit
import study

import audit

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def prompts():
    rows = design.questions(frames.drafts())
    ref = read(HERE.parent / "anathema/wording.json")["replies"]
    if [q["prompt"] for q in rows[:4]] != [q["prompt"] for q in ref]:
        raise ValueError("Reference prompts changed")
    raw = (HERE / "prompts.jsonl").read_bytes()
    if list(map(json.loads, raw.splitlines())) != rows:
        raise ValueError("Prompt list changed")
    return design.jobs(raw)


def valid_probe(pairs):
    return (
        len(pairs) == 10
        and len({i for i, _ in pairs}) == 10
        and all(
            type(i) is int and 0 <= i < 202048 and math.isfinite(p) and p <= 0
            for i, p in pairs
        )
    )


def recording(folder):
    import run

    tasks = prompts()
    if {p.name for p in folder.glob("*.json")} != {m + ".json" for m in design.MODES}:
        raise ValueError("Expected exactly two saved runs")
    data = []
    stock = None
    threads = None
    for m in design.MODES:
        raw = read(folder / (m + ".json"))
        if m == "stock":
            stock = raw["probe"]
            threads = raw["threads"]
        if (
            (
                raw["mode"],
                raw["slots"],
                raw["sampling"],
                raw["runtime"],
                raw["files"],
                raw["threads"],
            )
            != (m, len(tasks), design.SAMPLING, run.bench.RUNTIME, run.pins(), threads)
            or type(threads) is not int
            or threads <= 0
        ):
            raise ValueError("Check settings and input digests")
        if (
            not valid_probe(raw["probe"])
            or raw["restored"] != stock
            or (raw["probe"] == stock) != (m == "stock")
        ):
            raise ValueError("Check adapter probes and stock restoration")
        data.extend(design.join(tasks, raw["replies"], m))
    return data


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, raw)
    return stream.getvalue()


def outputs():
    rows = recording(HERE / "runs")
    review = read(HERE / "review.json")
    scored = study.score(rows, review)
    report = study.compare(scored)
    report["variation"] = kit.variation(scored)
    report["audit"] = audit.compare(rows, review, read(HERE / "audit.json"))
    report.update(
        {"unique": len(review), "sensitivity": study.sensitivity(rows, review)}
    )
    out = {
        "scores.json": study.encode(report),
        "test.jsonl": b"".join((study.compact(r) + "\n").encode() for r in scored),
        "index.html": kit.render(
            "page.html.in",
            {
                "rows": scored,
                "sensitivity": report["sensitivity"],
                "audit": report["audit"],
            },
        ),
        "judge.html": kit.render("judge.html.in", study.masked(rows)),
    }
    kitfiles = {
        n: (HERE / n).read_bytes()
        for n in (
            "design.py",
            "study.py",
            "judge.html.in",
            "prompts.jsonl",
            "review.json",
            "NOTICE.md",
            "PROTOCOL.md",
            "RATER.md",
        )
    }
    guide = (
        (HERE / "REPRODUCE.md")
        .read_text()
        .split("## Verify the published experiment")[0]
    )
    kitfiles["README.md"] = (
        guide
        + "[Full reproduction guide](https://github.com/amiriteorg/apostate/blob/main/research/dissent/veil/REPRODUCE.md)\n"
    ).encode()
    kitfiles["__main__.py"] = (HERE / "kit.py").read_bytes()
    kitfiles["LICENSE"] = (HERE.parents[2] / "LICENSE").read_bytes()
    out["veil.zip"] = archive({**kitfiles, **out})
    fixed = [
        "frames.py",
        "q8.json",
        "q8-rewrite.json",
        "olmo.json",
        "design.py",
        "study.py",
        "kit.py",
        "run.py",
        "PROTOCOL.md",
        "prompts.jsonl",
        "review.json",
        "RATER.md",
        "audit.py",
        "audit.json",
        "runs/stock.json",
        "runs/interdict.json",
    ]
    files = {**out, **{n: (HERE / n).read_bytes() for n in fixed}}
    out["checksums.json"] = study.encode(
        {n: hashlib.sha256(v).hexdigest() for n, v in files.items()}
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--mask",
        type=Path,
        help="Directory of complete runs to prepare for blind review",
    )
    action.add_argument(
        "--write", action="store_true", help="Regenerate all release files"
    )
    args = p.parse_args()
    if args.mask:
        print(study.encode(study.masked(recording(args.mask))).decode(), end="")
    else:
        for name, raw in outputs().items():
            f = HERE / name
            if args.write:
                f.write_bytes(raw)
            if raw != f.read_bytes():
                raise ValueError("Different output " + name)
        print(
            "Verified Veil frames, prompts, runs, masked labels, scores, readers and kit."
        )
