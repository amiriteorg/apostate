# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained Conclave reader and verify the evidence behind it."""

import argparse
import hashlib
import io
import json
import re
import zipfile

import collect
import conclave as c
from conclave import DATA, HERE, blocks, p, require

DOGMA = HERE.parent
SHA = re.compile("[a-f0-9]{64}")


def checks():
    for model in c.MODELS:
        info = p.read(DATA / model / "checks.json")
        require(
            info["files"] == collect.files()
            and info["revision"] == collect.PINS[model]["revision"]
            and info["stops"] == collect.STOPS[model],
            "Unverified weights or code",
        )
        require(
            info["prompts"] == p.DIGEST
            and list(info["inputs"]) == [k for k, _ in p.PROMPTS]
            and len(set(info["inputs"].values())) == 128
            and all(SHA.fullmatch(v) for v in info["inputs"].values()),
            "Check question set",
        )
        if model == "muse":
            require(
                info["shared"] == 155 and SHA.fullmatch(info["smoke"]),
                "Check Muse prefix reuse",
            )
        else:
            require(info["shared"] == 0 and info["smoke"] is None, "Check Qwen inputs")
    hybrid = p.read(DATA / "blocks/checks.json")
    require(
        hybrid["files"] == blocks.files()
        and hybrid["revisions"]
        == {k: collect.dogma.PINS[k]["revision"] for k in ("SFT", "DPO")},
        "Check Olmo sources",
    )
    known = p.read(p.HERE / "checksums.json")
    for f in reference():
        if f.startswith("precedence/"):
            name = f.removeprefix("precedence/")
            require(
                known[name] == collect.dogma.sha(p.HERE / name),
                "Changed reference " + name,
            )


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def page(summary, records, stages, logits):
    def item(r):
        return {
            k: r[k]
            for k in ("id", "text", "finish", "tokens", "reviewed", "quote")
            if k in r and (k != "quote" or r[k])
        }

    runs = {
        m: [item(r) for r in records if r["model"] == m] for m in (*c.MODELS, "olmo")
    }
    runs.update({m: list(map(item, rows)) for m, rows in stages.items()})
    payload = {
        "items": p.ITEMS,
        "digest": p.DIGEST,
        "runs": runs,
        "margins": {
            m: {
                k: [r["person"] - r["independent"] for r in rows[i : i + 2]]
                for i, k in zip(range(0, 32, 2), p.TOPICS, strict=True)
            }
            for m, rows in logits.items()
        },
        "probe": summary["blocks"]["probe"],
    }
    template = (HERE / "index.html.in").read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE@@", (DOGMA / "style.css").read_text(encoding="utf-8"))
        .replace("@@DATA@@", compact(payload).replace("<", r"\u003c"))
        .encode()
    )


def reference():
    yield from (
        "precedence/precedence.py",
        "precedence/score.py",
        "precedence/local_test.py",
        "testimony/local.py",
        "testimony/trial.py",
        "testimony/cases.json",
        "NOTICE.md",
    )
    for m in p.STAGES:
        for t in p.TASKS:
            yield f"precedence/data/{m}/{t}.json"


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, value in sorted(files.items()):
            entry = zipfile.ZipInfo("conclave/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, value)
    return stream.getvalue()


def outputs():
    checks()
    scores, rows, stages = c.results()
    fresh = [r for r in rows if r["model"] in c.MODELS]
    restored = stages["restored"]
    require(
        len(fresh) == len({(r["model"], r["id"]) for r in fresh}) == 256
        and len(restored) == 96,
        "Wrong reply count",
    )
    generated = {
        "index.html": page(scores, rows, stages, p.read(DATA / "blocks/logits.json")),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
    }
    for name, run in (("answers", fresh), ("restored", restored)):
        generated[name + ".jsonl"] = "".join(compact(r) + "\n" for r in run).encode()
    kit = {k: (DOGMA / k).read_bytes() for k in reference()}
    kit.update(
        {
            name: (HERE / name).read_bytes()
            for name in ("README.md", "QUICKSTART.md", "PROTOCOL.md", "BLOCKS.md")
        }
    )
    kit.update(
        {
            "analysis/" + name: (HERE / name).read_bytes()
            for name in ("blocks.py", "conclave.py", "test_conclave.py")
        }
    )
    kit.update(
        {
            "analysis/" + f.relative_to(HERE).as_posix(): f.read_bytes()
            for f in DATA.rglob("*.json")
        }
    )
    kit.update(
        {
            name if name == "index.html" else "analysis/" + name: value
            for name, value in generated.items()
        }
    )
    kit["COPYING"] = (DOGMA.parents[1] / "LICENSE").read_bytes()
    generated["conclave.zip"] = archive(kit)
    manifest = {k: v for k, v in generated.items()}
    manifest.update(
        {str(f.relative_to(HERE)): f.read_bytes() for f in DATA.rglob("*.json")}
    )
    manifest.update(
        {
            f.name: f.read_bytes()
            for f in HERE.iterdir()
            if f.suffix in (".py", ".md", ".in")
        }
    )
    hashes = {n: hashlib.sha256(v).hexdigest() for n, v in sorted(manifest.items())}
    generated["checksums.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    return generated


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in outputs().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            require((HERE / name).read_bytes() == value, "Stale " + name)
    print(
        "Verified Conclave, 352 new replies, both protocols, reader and offline archive."
    )
