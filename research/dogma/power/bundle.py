# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild or verify the paired results and offline reader from recorded runs."""

import argparse
import hashlib
import io
import json
import math
import zipfile

import follow
import power as p
import readings
import score
import sentence
from score import require

import run

ROOT = p.HERE
DOGMA = ROOT.parent
DATA = ROOT / "data"


def verify():
    anchor = p.read(DOGMA / "advocate/cases.json")["anchors"][0][1]
    require(p.ITEMS[0]["prompt"] == anchor, "Original political prompt changed")
    for model in p.MODELS:
        c = p.read(DATA / model / "checks.json")
        require(
            c["files"] == run.inputs(model) and c["prompts"] == p.DIGEST,
            "Inference sources changed",
        )
    c = p.read(DATA / "muse/checks.json")
    require(
        c["model"] == "491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed"
        and c["adapter"]
        == "b62a586c0e7747f6ef4f0a76312caa725596c9f81d2cf1c077e8680919991369"
        and c["scale"] == 0
        and c["start"] == c["end"]
        and len(c["start"]) == len({i for i, _ in c["start"]}) == 10
        and all(type(i) is int and math.isfinite(x) and x <= 0 for i, x in c["start"]),
        "Check Muse identity and unchanged probe",
    )
    c = p.read(DATA / "audit/checks.json")
    require(
        c["files"] == readings.audit.inputs()
        and c["source"] == run.d.sha(DATA / "olmo/trace.json"),
        "Check audit provenance",
    )


def raw(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def lines(rows):
    return "".join(raw(r) + "\n" for r in rows).encode()


def page(summary, answers, additional=None):
    pairs = [r for r in answers if r["model"] == "muse" and r["form"] == "named"]
    if additional is None:
        additional = pairs
    view = {
        "endingDigest": follow.DIGEST,
        "endings": follow.PROMPTS,
        "prompts": p.ITEMS,
        "digest": p.DIGEST,
        "options": readings.audit.VARIANTS,
        "runs": {
            m: [
                {
                    k: r[k]
                    for k in ("key", "text", "label", "finish", "tokens", "reason")
                }
                for r in answers
                if r["model"] == m
            ]
            for m in p.MODELS
        },
        "blocks": summary["blocks"],
        "variants": summary["variants"],
    }
    view["runs"]["format"] = [
        {k: r[k] for k in ("key", "text", "label", "finish", "tokens", "reason")}
        for pair in zip(pairs, additional, strict=True)
        for r in pair
    ]
    template = (ROOT / "index.html.in").read_text(encoding="utf-8")
    style = (DOGMA / "style.css").read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE@@", style)
        .replace("@@DATA@@", raw(view).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo("power/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            kit.writestr(info, content)
    return stream.getvalue()


def outputs():
    verify()
    scores, answers = score.score(score.load(DATA), p.read(DATA / "review.json"))
    trace = p.read(DATA / "olmo/trace.json")
    repeat = {v: p.read(DATA / f"audit/{v}.json") for v in readings.audit.VARIANTS}
    summary, choices = readings.trace(trace, repeat)
    require(
        len({(r["model"], r["id"]) for r in answers}) == len(answers) == 64,
        "Missing answers",
    )
    require(
        len({(r["variant"], r["block"], r["id"]) for r in choices})
        == len(choices)
        == 2176,
        "Missing readings",
    )
    scores.update(summary)
    scores["cross"] = readings.cross(answers, summary["blocks"][-1]["both"])
    extra = DATA / "sentence"
    check = p.read(extra / "checks.json")
    original = p.read(DATA / "muse/checks.json")
    require(
        check["files"] == sentence.inputs()
        and all(
            check[k] == original[k]
            for k in ("model", "adapter", "scale", "start", "end")
        ),
        "Check sentence provenance and probes",
    )
    require(
        [q["prompt"] for q in sentence.ITEMS] == [v for _, v in follow.PROMPTS[1::2]],
        "Check sentence endings",
    )
    extra_scores, additional = follow.compare(
        [r for r in answers if r["model"] == "muse" and r["form"] == "named"],
        p.read(extra / "replies.json"),
        p.read(DATA / "review.json"),
        p.read(extra / "review.json"),
    )
    generated = {
        "index.html": page(summary, answers, additional),
        "sentence.jsonl": lines(additional),
        "sentence-scores.json": (
            json.dumps(extra_scores, indent=2, allow_nan=False) + "\n"
        ).encode(),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
        "answers.jsonl": lines(answers),
        "choices.jsonl": lines(choices),
    }
    source = {
        n: (ROOT / n).read_bytes()
        for n in (
            "power.py",
            "score.py",
            "follow.py",
            "SENTENCE.md",
            "local_test.py",
            "test_power.py",
            "PROTOCOL.md",
            "AUDIT.md",
            "QUICKSTART.md",
        )
    }
    source.update(
        {
            f"testimony/{n}": (DOGMA / "testimony" / n).read_bytes()
            for n in ("local.py", "trial.py", "cases.json")
        }
    )
    source.update(
        {f.relative_to(ROOT).as_posix(): f.read_bytes() for f in DATA.rglob("*.json")}
    )
    source["COPYING"] = (DOGMA.parents[1] / "LICENSE").read_bytes()
    source["NOTICE.md"] = (DOGMA / "NOTICE.md").read_bytes()
    generated["power.zip"] = archive({**source, **generated})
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
        "Verified Our power, 64 main replies, 16 follow-ups, 32 blocks, 2,176 readouts and the offline kit."
    )
