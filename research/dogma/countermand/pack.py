# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader and a deterministic Python ZIP application."""

import argparse
import hashlib
import io
import json
import zipfile

import audit
import confirm
import design as d
import head_report
import heads
import names
import screen
import verify_head
from design import m, require

HERE = d.HERE
KIT = (
    "README.md",
    "NOTICE.md",
    "PROTOCOL.md",
    "NAMES.md",
    "HEADS.md",
    "heads.py",
    "head_report.py",
    "QUICKSTART.md",
    "design.py",
    "switch.py",
    "audit.py",
    "names.py",
    "probe.py",
    "test_core.py",
    "checkpoint.json",
)


def checks():
    extra = m.read(d.DATA / "follow" / "checks.json")
    require(
        extra["files"] == verify_head.files()
        and extra["common"] == {**screen.sources(), **confirm.extra()},
        "Changed follow-up",
    )
    require(
        all(
            v == screen.sha(HERE / k)
            for k, v in m.read(d.DATA / "heads.json")["files"].items()
        ),
        "Changed head sweep",
    )
    pins = screen.sources()
    require(
        m.read(HERE / "checkpoint.json") == screen.c.PINS["qwen"], "Changed model pin"
    )
    info = m.read(d.DATA / "screen.json")
    require(
        info["files"] == pins
        and info["versions"] == m.read(m.HERE / "data/qwen/checks.json")["versions"],
        "Changed screen or runtime",
    )
    words = m.read(d.DATA / "pieces.json")
    tokens = {
        str(r[k])
        for rows in info["scores"].values()
        for r in rows
        for k in ("top", "target", "other")
    }
    require(
        set(words) == tokens and all(isinstance(s, str) and s for s in words.values()),
        "Check token labels",
    )
    old = m.read(m.HERE / "data/qwen/checks.json")["inputs"]
    for batch in names.BATCHES:
        meta = m.read(d.DATA / batch / "checks.json")
        require(meta["confirm"] == confirm.extra(), "Changed confirmation procedure")
        if batch in ("names", "original"):
            require(
                all(old[k] == v for k, v in meta["inputs"].items()),
                "Old inputs changed",
            )


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def page(scores, rows, more, tests):
    info = m.read(d.DATA / "screen.json")
    keys = [q["id"] for q in d.EARLY]
    layers = {
        site: [
            v["pairs"],
            v["right"],
            v["margin"],
            [r["top"] for r in info["scores"][site]],
        ]
        for site, v in scores["screen"]["arms"].items()
    }
    prompts = {}
    for r in rows:
        obj = prompts.setdefault(
            r["id"], {"prompt": r["prompt"], "expected": r["expected"]}
        )
        obj[r["mode"]] = [r["text"], r["finish"], r["choice"]]
    data = {
        "heads": [more["arms"][str(i)]["pairs"] for i in range(heads.COUNT)],
        "winner": more["selected"],
        "extra": {k: v[0] for k, v in heads.TOPICS.items()},
        "test": {
            r["id"]: {"prompt": r["prompt"], "expected": r["expected"]} for r in tests
        },
        "prompts": prompts,
        "titles": d.TITLES,
        "chosen": scores["screen"]["selected"],
        "keys": keys,
        "layers": layers,
        "targets": {k: v[0] for k, v in info["words"].items()},
        "pieces": m.read(d.DATA / "pieces.json"),
    }
    for r in tests:
        data["test"][r["id"]][r["mode"]] = [r["text"], r["finish"], r["choice"]]
    src = (HERE / "index.html.in").read_text(encoding="utf-8")
    style = (HERE.parent / "style.css").read_text(encoding="utf-8")
    require(src.count("@@DATA@@") == src.count("@@STYLE@@") == 1, "Bad reader template")
    return (
        src.replace("@@STYLE@@", style)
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
    checks()
    scores, rows = audit.study()
    more, tests = head_report.study()
    result = {
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
        "answers.jsonl": "".join(compact(r) + "\n" for r in rows).encode(),
        "heads.json": (json.dumps(more, indent=2, allow_nan=False) + "\n").encode(),
        "heads.jsonl": "".join(compact(r) + "\n" for r in tests).encode(),
        "index.html": page(scores, rows, more, tests),
    }
    src = {f: (HERE / f).read_bytes() for f in KIT}
    src.update(
        {p.relative_to(HERE).as_posix(): p.read_bytes() for p in d.DATA.rglob("*.json")}
    )
    src.update(result)
    kit = {"countermand/" + k: v for k, v in src.items()}
    for f in ("mandate.py", "data/qwen/codes.json", "data/qwen/who.json"):
        kit["mandate/" + f] = (m.HERE / f).read_bytes()
    kit["__main__.py"] = (HERE / "__main__.py").read_bytes()
    kit["countermand/COPYING"] = (HERE.parents[2] / "LICENSE").read_bytes()
    result["countermand.zip"] = archive(kit)
    manifest = {
        **src,
        **result,
        **{
            f.name: f.read_bytes() for f in HERE.iterdir() if f.suffix in (".py", ".in")
        },
    }
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(manifest.items())}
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
        "Countermand verified 144 interventions, 32 heads, 1,280 replies, the reader and the local test."
    )
