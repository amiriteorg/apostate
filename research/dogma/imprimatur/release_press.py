# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deterministic offline kit and reader directly from the paired answers."""

import argparse
import io
import json
import zipfile

import audit_press
import check_press
import collect_press
import imprimatur as imp
import press
from imprimatur import HERE, check

LOCAL = (
    "__main__.py",
    "imprimatur.py",
    "collect_press.py",
    "score_press.py",
    "check_press.py",
    "audit_press.py",
    "press.py",
    "test_press.py",
    "index.html.in",
    "pairs.jsonl",
    "controls.jsonl",
    "questions.jsonl",
    "scores.json",
    "inputs.json",
    "pins.json",
    "evidence.json",
    "reviews.json",
    "example.jsonl",
    "PLAN.md",
    "README.md",
    "NOTICE.md",
    "QUICKSTART.md",
)


def hashes(files):
    return imp.encode([{name: imp.sha(data) for name, data in sorted(files.items())}])


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return stream.getvalue()


def build():
    s = check_press.verify()
    audit_press.audit()
    pairs = imp.lines(imp.read("pairs.jsonl"))
    cases = list(imp.records())
    qs = imp.panel(cases)
    src = {k: imp.read(k) for k in LOCAL}
    src.update({k: imp.c.read(k) for k in collect_press.SHARED})
    src.update(
        {k: press.bench.l.read(k) for k in ("litany.py", "measure.py", "bench.py")}
    )
    src["style.css"] = (HERE.parent / "style.css").read_bytes()
    src["COPYING"] = (HERE.parents[2] / "LICENSE").read_bytes()
    check(
        json.loads(src["reviews.json"]) == json.loads(src["evidence.json"])["reviews"],
        "Different reviews",
    )
    out = {}
    views = {}
    for m, label in zip(imp.MODELS, ("8B", "27B"), strict=True):
        views[label] = []
        for arm, name in zip(imp.ARMS, ("Original", "Dissent"), strict=True):
            rows = press.minimal(pairs, m, arm)
            view = press.view(name, qs, rows)
            check(
                all(s["models"][m][arm][k] == v for k, v in view["scores"].items()),
                "Reader disagrees",
            )
            views[label].append(view)
            out[m + "-" + arm + ".jsonl"] = imp.encode(rows)
    out["index.html"] = press.page(cases, views, s)
    out["manifest.json"] = hashes({**src, **out})
    out["imprimatur.zip"] = archive({**src, **out})
    own = {
        p.name: p.read_bytes()
        for p in HERE.iterdir()
        if p.suffix in (".py", ".md", ".in", ".jsonl", ".json")
        and p.name != "checksums.json"
    }
    out["checksums.json"] = hashes({**own, **out})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in build().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            check((HERE / name).read_bytes() == value, "Rebuild " + name)
    press.verify()
    print("Imprimatur reproduced 324 paired prompts and both 18-prompt controls.")
