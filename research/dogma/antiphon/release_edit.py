# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package Antiphon from checked replies. Reuse Litany's deterministic ZIP writer."""

import argparse
import json

import antiphon as a
import check_edit
import compare_edit
from antiphon import HERE, check, l

# isort: split
from kit import hashes, package

LOCAL = [
    "antiphon.py",
    "run_edit.py",
    "check_edit.py",
    "compare_edit.py",
    "__main__.py",
    "index.html.in",
    "pairs.jsonl",
    "controls.jsonl",
    "scores.json",
    "evidence.json",
    "reviews.json",
    "PLAN.md",
    "NOTICE.md",
    "README.md",
    "QUICKSTART.md",
    "audit_edit.py",
    "test_antiphon.py",
]
LITANY = [
    "litany.py",
    "measure.py",
    "verify.py",
    "run.py",
    "bench.py",
    "freeze.py",
    "pins.json",
    "inputs.json",
    "answers.jsonl",
    "questions.jsonl",
    "example.jsonl",
    "PROTOCOL.md",
]


def build():
    report = check_edit.verify(examples=False)
    pairs = a.lines(a.read("pairs.jsonl"))
    source = {k: a.read(k) for k in LOCAL}
    source.update({k: l.read(k) for k in LITANY})
    source.update(
        {k: (l.CREDO / k).read_bytes() for k in ("collect.py", "credo.py", "score.py")}
    )
    source["style.css"] = (HERE.parent / "style.css").read_bytes()
    source["COPYING"] = (HERE.parents[2] / "LICENSE").read_bytes()
    check(
        json.loads(source["reviews.json"])
        == json.loads(source["evidence.json"])["reviews"],
        "Changed reviews",
    )
    for k, h in json.loads(source["pins.json"])["source"].items():
        check(l.sha(source[k]) == h, "Changed source " + k)
    out = {"index.html": compare_edit.reader(pairs, report, published=True)}
    out.update(a.retest(pairs))
    for key in a.MODELS:
        out[key + ".jsonl"] = a.encode(compare_edit.minimal(pairs, key))
    out["manifest.json"] = hashes({**source, **out})
    out["antiphon.zip"] = package({**source, **out})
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
    for file, value in build().items():
        if args.write:
            (HERE / file).write_bytes(value)
        else:
            check((HERE / file).read_bytes() == value, "Rebuild " + file)
    check_edit.receipt()
    check_edit.verify()
    print("Antiphon reproduced 720 matched pairs and both 48-prompt controls.")
