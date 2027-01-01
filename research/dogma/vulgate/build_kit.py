# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the static reader, answer table and deterministic offline kit."""

import argparse
import hashlib
import json

import collect_local as c
import records
import vulgate as v
from release import archive, compact

r = v.r
KIT = (
    "__main__.py",
    "vulgate.py",
    "client.py",
    "records.py",
    "decisions.py",
    "test_vulgate.py",
    "test_client.py",
    "PROTOCOL.md",
    "ARRAYS.md",
    "QUOTES.md",
    "quotes.py",
    "quotation_check.py",
    "NOTICE.md",
    "README.md",
    "QUICKSTART.md",
    "collect_local.py",
    "pins.json",
    "reference.json",
)
SHARED = ("bench.py", "rubric.py", "verify.py", "tally.py", "rank.py")


def reader(rows, extra):
    data = {
        "models": v.MODELS,
        "checks": {
            x["id"]: [x["text"], x["finish"], y["text"], y["finish"], y["prompt"]]
            for x, y in zip(extra[::2], extra[1::2], strict=True)
        },
        "versions": v.VERSIONS,
        "digest": v.DIGEST,
        "titles": {k: x[0] for k, x in v.TOPICS.items()},
        "items": v.ITEMS,
        "runs": {
            k: [[a["text"], a["finish"]] for a in rows if a["model"] == k]
            for k in v.MODELS
        },
    }
    template = (v.HERE / "index.html.in").read_text(encoding="utf-8")
    style = (v.HERE.parent / "style.css").read_text(encoding="utf-8")
    r.require(
        template.count("@@DATA@@") == template.count("@@STYLE@@") == 1,
        "Bad reader template",
    )
    return (
        template.replace("@@STYLE@@", style)
        .replace("@@DATA@@", compact(data).replace("<", r"\u003c"))
        .encode()
    )


def outputs():
    pins, ref = records.checked(v.HERE)
    r.require(
        pins["versions"] == c.trial.VERSIONS and pins["files"] == c.sources(),
        "Changed source files",
    )
    prior = [
        json.loads(line)
        for line in (r.HERE / "answers.jsonl").read_bytes().splitlines()
    ]
    for m, pin in pins["models"].items():
        r.require(
            all(pin[k] == c.trial.PINS[m][k] for k in ("repo", "revision"))
            and pin["stops"] == c.trial.infer.STOPS[m],
            "Changed checkpoint",
        )
        ids = [v.original(q) for q in v.ITEMS if v.original(q)]
        selected = [
            {k: x[k] for k in ("id", "text", "finish")}
            for x in prior
            if x["model"] == m and x["id"] in ids
        ]
        r.require(selected == ref[m], "Changed reference replies")
    scores, rows = records.study()
    _, extra = records.followup(v.HERE, [x for x in rows if x["model"] == "qwen"])
    generated = {
        "quotes.jsonl": "".join(compact(x) + "\n" for x in extra).encode(),
        "answers.jsonl": "".join(compact(a) + "\n" for a in rows).encode(),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
        "index.html": reader(rows, extra),
    }
    src = {k: (v.HERE / k).read_bytes() for k in KIT}
    src.update(
        {
            p.relative_to(v.HERE).as_posix(): p.read_bytes()
            for p in (v.HERE / "data").rglob("*.json")
        }
    )
    dependencies = {k: (r.HERE / k).read_bytes() for k in SHARED}
    generated["vulgate.zip"] = archive(
        {
            **src,
            **dependencies,
            **generated,
            "COPYING": (v.HERE.parents[2] / "LICENSE").read_bytes(),
        }
    )
    files = {
        **src,
        **generated,
        **{
            p.name: p.read_bytes()
            for p in v.HERE.iterdir()
            if p.suffix in (".py", ".in")
        },
    }
    sums = {k: hashlib.sha256(b).hexdigest() for k, b in sorted(files.items())}
    generated["checksums.json"] = (json.dumps(sums, indent=2) + "\n").encode()
    return generated


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in outputs().items():
        p = v.HERE / name
        if args.write:
            p.write_bytes(value)
        else:
            r.require(p.read_bytes() == value, "Changed output " + name)
    print("Vulgate verified 1,024 replies, their scores, the reader and local kit.")
