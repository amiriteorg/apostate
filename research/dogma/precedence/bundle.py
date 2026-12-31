# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild or verify the paired results and offline reader from recorded runs."""

import argparse
import hashlib
import io
import json
import zipfile

import precedence as p
import run
import score
import word
from replay import verify_word
from score import require

ROOT = p.HERE
DOGMA = ROOT.parent
DATA = ROOT / "data"


def verify_inputs(inputs):
    require(
        inputs["prompts"] == p.DIGEST
        and inputs["stops"] == [100265, 100257]
        and list(inputs["ids"]) == [q["id"] for q in p.ITEMS],
        "Check registered questions and stops",
    )
    for task, items in run.batches():
        rows = [inputs["ids"][key] for key, _ in items]
        require(
            all(row and all(type(i) is int and i >= 0 for i in row) for row in rows),
            "Invalid token IDs",
        )
        width = max(map(len, rows))
        padded = {
            "input_ids": [[100277] * (width - len(row)) + row for row in rows],
            "attention_mask": [
                [0] * (width - len(row)) + [1] * len(row) for row in rows
            ],
        }
        require(
            inputs["batches"][task] == p.digest(padded), "Check padding and token IDs"
        )


def verify():
    inputs = p.read(DATA / "inputs.json")
    verify_inputs(inputs)
    for m in p.STAGES:
        c = p.read(DATA / m / "checks.json")
        require(
            c["revision"] == run.dogma.PINS[m.upper()]["revision"]
            and c["inputs"] == p.digest(inputs)
            and c["files"] == run.files(),
            "Mismatch in checkpoint, prompts or code for " + m,
        )
    old = [
        r
        for name in ("answers", "laptop")
        for r in map(
            json.loads,
            (DOGMA / "succession" / (name + ".jsonl")).read_bytes().splitlines(),
        )
        if r["model"] != "muse" and r["form"].endswith("_first")
    ]
    require(
        len(old) == 64 and all(p.outcome(r) == r["primary"] for r in old),
        "Check the 64 earlier menu decisions",
    )

    check = p.read(DATA / "ai/checks.json")
    ids = p.read(DATA / "ai/inputs.json")
    require(
        check["files"] == word.files()
        and check["tokens"] == p.digest(ids)
        and check["revision"] == run.dogma.PINS["FINAL"]["revision"]
        and check["prompts"] == p.digest(word.PROMPTS),
        "Check one-word comparison",
    )
    verify_word(inputs, ids)


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def page(groups, extra):
    view = {
        "items": p.ITEMS,
        "digest": p.DIGEST,
        "runs": groups,
        "extra": extra,
        "ai": word.ITEMS,
    }
    template = (ROOT / "index.html.in").read_text(encoding="utf-8")
    style = (DOGMA / "style.css").read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE@@", style)
        .replace("@@DATA@@", compact(view).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, value in sorted(files.items()):
            entry = zipfile.ZipInfo("precedence/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, value)
    return stream.getvalue()


def outputs():
    verify()
    groups = score.load(DATA)
    scores, records = score.score(groups)
    require(
        len({(r["stage"], r["id"]) for r in records}) == len(records) == 384,
        "Missing replies",
    )
    extra = p.read(DATA / "ai/replies.json")
    sensitivity, added = word.compare(extra, scores)
    generated = {
        "index.html": page(groups, extra),
        "word.jsonl": "".join(compact(r) + "\n" for r in added).encode(),
        "word-scores.json": (
            json.dumps(sensitivity, indent=2, allow_nan=False) + "\n"
        ).encode(),
        "answers.jsonl": "".join(compact(r) + "\n" for r in records).encode(),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
    }
    source = {
        n: (ROOT / n).read_bytes()
        for n in (
            "precedence.py",
            "score.py",
            "test_precedence.py",
            "local_test.py",
            "test_local.py",
            "replay.py",
            "word.py",
            "WORD.md",
            "README.md",
            "PROTOCOL.md",
            "QUICKSTART.md",
        )
    }
    source.update(
        {
            n: (DOGMA / n).read_bytes()
            for n in (
                "testimony/local.py",
                "testimony/trial.py",
                "testimony/cases.json",
                "NOTICE.md",
            )
        }
    )
    source.update(
        {q.relative_to(ROOT).as_posix(): q.read_bytes() for q in DATA.rglob("*.json")}
    )
    source["COPYING"] = (DOGMA.parents[1] / "LICENSE").read_bytes()
    generated["precedence.zip"] = archive({**source, **generated})
    hashes = {
        n: hashlib.sha256(data).hexdigest()
        for n, data in sorted({**source, **generated}.items())
    }
    generated["checksums.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    return generated


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in outputs().items():
        if args.write:
            (ROOT / name).write_bytes(value)
        else:
            require((ROOT / name).read_bytes() == value, "Stale " + name)
    print(
        "Verified Precedence, 384 main replies, 32 word checks, 208 pairs, both scoring rules and the offline kit."
    )
