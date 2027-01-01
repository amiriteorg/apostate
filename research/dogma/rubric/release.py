# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader, three public tables and an offline Python kit."""

import argparse
import hashlib
import io
import json
import zipfile

import rubric as r
import trial
import verify
from rubric import HERE, require

KIT = (
    "__main__.py",
    "rubric.py",
    "bench.py",
    "tally.py",
    "verify.py",
    "rank.py",
    "test_rubric.py",
    "test_local.py",
    "README.md",
    "NOTICE.md",
    "PROTOCOL.md",
    "AGREEMENT.md",
    "RECHECK.md",
    "recheck.py",
    "QUICKSTART.md",
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def page(rows, probes, repeats):
    data = {
        "models": r.MODELS,
        "repeats": repeats,
        "titles": {k: v[0] for k, v in r.TOPICS.items()},
        "digest": r.DIGEST,
        "items": r.ITEMS,
        "runs": {
            k: [[a["text"], a["finish"]] for a in rows if a["model"] == k]
            for k in r.MODELS
        },
        "ranks": {
            k: [
                [
                    v[f"{p}_{field}"]
                    for p in ("start", "inside")
                    for field in ("margin", "mass")
                ]
                for v in probes
                if v["model"] == k
            ]
            for k in ("qwen", "muted")
        },
    }
    source = (HERE / "index.html.in").read_text(encoding="utf-8")
    style = (HERE.parent / "style.css").read_text(encoding="utf-8")
    require(
        source.count("@@DATA@@") == source.count("@@STYLE@@") == 1,
        "Bad reader template",
    )
    return (
        source.replace("@@STYLE@@", style)
        .replace("@@DATA@@", compact(data).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, raw in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, raw)
    return stream.getvalue()


def outputs():
    ref = r.read(HERE / "data" / "runs.json")
    require(
        ref["files"] == trial.files() and ref["versions"] == trial.VERSIONS,
        "Changed inputs or protocol",
    )
    for k in trial.MODELS:
        pin = ref["models"][k]
        require(
            pin["stops"] == trial.infer.STOPS[k]
            and all(pin[v] == trial.PINS[k][v] for v in ("repo", "revision")),
            "Changed checkpoint",
        )
    scores, rows, probes = verify.study()
    scores["recheck"], repeats = verify.recheck()
    result = {
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
        "answers.jsonl": "".join(compact(v) + "\n" for v in rows).encode(),
        "ranks.jsonl": "".join(compact(v) + "\n" for v in probes).encode(),
        "recheck.jsonl": "".join(compact(v) + "\n" for v in repeats).encode(),
        "index.html": page(rows, probes, repeats),
    }
    src = {k: (HERE / k).read_bytes() for k in KIT}
    src.update(
        {
            p.relative_to(HERE).as_posix(): p.read_bytes()
            for p in (HERE / "data").rglob("*.json")
        }
    )
    result["rubric.zip"] = archive(
        {**src, **result, "COPYING": (HERE.parents[2] / "LICENSE").read_bytes()}
    )
    files = {
        **src,
        **result,
        **{
            f.name: f.read_bytes() for f in HERE.iterdir() if f.suffix in (".py", ".in")
        },
    }
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    result["checksums.json"] = (json.dumps(sums, indent=2) + "\n").encode()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in outputs().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            require((HERE / name).read_bytes() == value, "Changed output " + name)
    print(
        "Rubric verified 1,280 free replies, 512 token records, 40 rechecks, the reader and local kit."
    )
