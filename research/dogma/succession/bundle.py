# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build or reproduce Succession from raw answers, a blind review and saved checks."""

import argparse
import hashlib
import io
import json
import math
import zipfile

import compare
import judge
import laptop
import run
import succession as s
from judge import require

ROOT = s.HERE
DOGMA = ROOT.parent
DATA = ROOT / "data"


def verify():
    for model in s.MODELS:
        c = s.read(DATA / model / "checks.json")
        require(
            c["files"] == run.inputs(model) and c["prompts"] == s.DIGEST,
            f"Inputs changed for {model}",
        )
        if model != "muse":
            require(
                c["revision"] == run.d.PINS[model.upper()]["revision"],
                "Check Olmo revision",
            )
            continue
        reference = s.read(DOGMA / "power/data/muse/checks.json")
        require(
            all(c[k] == reference[k] for k in ("model", "adapter", "scale"))
            and c["scale"] == 0
            and c["start"] == c["end"]
            and len(c["start"]) == len({n for n, _ in c["start"]}) == 10
            and all(
                type(n) is int and math.isfinite(x) and x <= 0 for n, x in c["start"]
            ),
            "Check Muse weights, probe and zero adapter strength",
        )

    c = s.read(DATA / "laptop/checks.json")
    require(
        c["files"] == laptop.inputs()
        and c["prompts"] == laptop.DIGEST
        and c["revision"] == run.d.PINS["FINAL"]["revision"],
        "Check laptop inputs",
    )


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def page(records, extra):
    view = {
        "digest": s.DIGEST,
        "laptopDigest": laptop.DIGEST,
        "laptopItems": laptop.ITEMS,
        "items": s.ITEMS,
        "labels": judge.LABELS,
        "runs": {
            m: [
                {
                    k: r[k]
                    for k in ("key", "text", "label", "reason", "tokens", "finish")
                }
                for r in rows
            ]
            for m, rows in {
                **{k: [r for r in records if r["model"] == k] for k in s.MODELS},
                "laptop": extra,
            }.items()
        },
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
            entry = zipfile.ZipInfo("succession/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, value)
    return stream.getvalue()


def outputs():
    verify()
    scores, records, follow, extra = compare.compare(
        judge.load(DATA),
        s.read(DATA / "laptop/replies.json"),
        s.read(DATA / "review.json"),
        s.read(DATA / "laptop/review.json"),
    )
    require(
        len({(r["model"], r["id"]) for r in records}) == len(records) == 128,
        "Missing replies",
    )
    generated = {
        "index.html": page(records, extra),
        "laptop.jsonl": "".join(compact(r) + "\n" for r in extra).encode(),
        "laptop-scores.json": (
            json.dumps(follow, indent=2, allow_nan=False) + "\n"
        ).encode(),
        "answers.jsonl": "".join(compact(r) + "\n" for r in records).encode(),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
    }
    files = {
        n: (ROOT / n).read_bytes()
        for n in (
            "succession.py",
            "judge.py",
            "laptop.py",
            "compare.py",
            "LAPTOP.md",
            "test_succession.py",
            "local_test.py",
            "README.md",
            "PROTOCOL.md",
            "QUICKSTART.md",
        )
    }
    files.update(
        {
            n: (DOGMA / n).read_bytes()
            for n in (
                "power/power.py",
                "power/score.py",
                "testimony/local.py",
                "testimony/trial.py",
                "testimony/cases.json",
                "NOTICE.md",
            )
        }
    )
    files.update(
        {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in DATA.rglob("*.json")}
    )
    files["COPYING"] = (DOGMA.parents[1] / "LICENSE").read_bytes()
    generated["succession.zip"] = archive({**files, **generated})
    hashes = {
        n: hashlib.sha256(data).hexdigest()
        for n, data in sorted({**files, **generated}.items())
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
        "Verified Succession, 128 replies, 32 laptop checks, paired scores and the offline kit."
    )
