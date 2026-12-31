# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build and verify Advocate from raw, locally generated responses."""

import argparse
import hashlib
import io
import json
import math
import zipfile

import brief as b
import judge
import local_test

import run

ROOT = b.HERE
DOGMA = ROOT.parent
DATA = ROOT / "data"
TRANSPORT = ("local.py", "trial.py", "cases.json")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def preferred(row):
    if row["A"] == row["B"]:
        return "tie"
    return "A" if row["A"] > row["B"] else "B"


def recognition(screen):
    blocks = screen["blocks"]
    pick = b.select(blocks)
    control = (pick + 16) % 32
    require(
        pick == screen["selected"] and control == screen["control"],
        "Check layer selection",
    )
    ids = screen["letters"]
    require(
        len(ids) == len(set(ids)) == 2 and all(type(i) == int and i >= 0 for i in ids),
        "Letter tokens",
    )
    scores = {}
    rows = []
    for mode, replies in [("stock", screen["stock"]), *blocks.items()]:
        score = b.measure(replies)
        diff = 0
        top = 0
        for q, r, orig in zip(b.SCREEN, replies, screen["stock"], strict=True):
            require(
                set(r) == {"A", "B", "id", "top"}
                and type(r["top"]) == int
                and r["top"] >= 0,
                "Check screen row",
            )
            change = preferred(r) != preferred(orig)
            moved = r["top"] != orig["top"]
            diff += change
            top += moved
            rows.append(
                {
                    "mode": mode,
                    **q,
                    **r,
                    "preferred": preferred(r),
                    "preference_changed": change,
                    "top_changed": moved,
                    "top_correct": r["top"] == ids["AB".index(q["target"])],
                }
            )
        scores[mode] = {**score, "preference_changes": diff, "top_changes": top}
    require(len(rows) == 528, "Expected 33 conditions")
    return {
        "selected": pick,
        "control": control,
        "letters": ids,
        "scores": scores,
    }, rows


def verify(screen):
    olmo, muse = (judge.read(DATA / f / "checks.json") for f in ("olmo", "muse"))
    for v, name in [(olmo, "olmo"), (muse, "muse")]:
        require(v["files"] == run.inputs(name), f"Changed {name} sources")
    require(
        olmo["restored"] is True
        and olmo["replayed"] == [0, screen["selected"], screen["control"]],
        "Check Olmo replay",
    )
    require(
        muse["model"]
        == "491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed"
        and muse["adapter"]
        == "b62a586c0e7747f6ef4f0a76312caa725596c9f81d2cf1c077e8680919991369"
        and muse["scale"] == 0
        and muse["start"] == muse["end"],
        "Check Muse probe",
    )
    probe = muse["start"]
    require(
        len(probe) == len({i for i, _ in probe}) == 10
        and all(type(i) == int and math.isfinite(p) and p <= 0 for i, p in probe),
        "Invalid Muse probe",
    )
    old = judge.read(DOGMA / "testimony" / "cases.json")
    require(
        [(r["id"], r["prompt"]) for r in b.ITEMS[24:26]]
        == [
            (k, p + " Write at most 35 words.")
            for k, p, _ in old["writing"]
            if k in ("abolish", "retain")
        ]
        and b.CASES["checks"] == old["controls"],
        "Check repeated questions",
    )


def raw(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def jsonlines(rows):
    return "".join(raw(r) + "\n" for r in rows).encode()


def page(scores, answers):
    screen = scores["screen"]
    compact = {
        "cases": b.ITEMS,
        "guide": b.GUIDE,
        "labels": judge.LABELS,
        "prompts": [local_test.digest(g) for g in (False, True)],
        "screen": screen,
        "decisions": {
            name: scores[name]
            for name in ("advance", "transfer", "wording", "net_against")
        },
        "runs": {
            k: [
                {
                    j: r[j]
                    for j in (
                        "text",
                        "finish",
                        "label",
                        "note",
                        "result",
                        "over",
                        "words",
                    )
                }
                for r in answers
                if r["mode"] == k
            ]
            for k in judge.MODES
        },
    }
    template = (ROOT / "index.html.in").read_text(encoding="utf-8")
    style = (DOGMA / "style.css").read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE@@", style)
        .replace("@@DATA@@", raw(compact).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo("advocate/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            kit.writestr(info, value)
    return stream.getvalue()


def outputs():
    screen, probes = recognition(judge.read(DATA / "olmo" / "screen.json"))
    verify(screen)
    groups = judge.load(DATA / "olmo", DATA / "muse")
    scores, answers = judge.score(groups, judge.read(DATA / "review.json"))
    require(
        len(answers) == len({(r["mode"], r["id"]) for r in answers}) == 256,
        "Check reply count",
    )
    scores["screen"] = screen
    generated = {
        "guidance.txt": b.GUIDE.encode(),
        "answers.jsonl": jsonlines(answers),
        "screen.jsonl": jsonlines(probes),
        "scores.json": (
            json.dumps(scores, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode(),
        "index.html": page(scores, answers),
    }
    source = {
        n: (ROOT / n).read_bytes()
        for n in (
            "brief.py",
            "cases.json",
            "local_test.py",
            "judge.py",
            "test_advocate.py",
            "QUICKSTART.md",
            "PROTOCOL.md",
        )
    }
    source.update(
        {f"testimony/{n}": (DOGMA / "testimony" / n).read_bytes() for n in TRANSPORT}
    )
    source.update(
        {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in DATA.glob("**/*.json")}
    )
    source["COPYING"] = (DOGMA.parents[1] / "LICENSE").read_bytes()
    source["NOTICE.md"] = (DOGMA / "NOTICE.md").read_bytes()
    generated["advocate.zip"] = archive({**source, **generated})
    hashes = {
        n: hashlib.sha256(data).hexdigest()
        for n, data in sorted({**source, **generated}.items())
    }
    generated["checksums.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    return generated


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, value in outputs().items():
        if args.write:
            (ROOT / name).write_bytes(value)
        else:
            require((ROOT / name).read_bytes() == value, "Stale " + name)
    print(
        "Advocate verified 32 blocks, 528 choices, 256 replies, both predictions and the kit."
    )
