# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a single offline reader and a deterministic, runnable Mandate ZIP."""

import argparse
import hashlib
import io
import json
import re
import zipfile

import followup
import infer
import mandate as m
import measure as s
import menu

HERE = m.HERE
SHA = re.compile("[a-f0-9]{64}")


def checks():
    pins = infer.files()
    runs = {}
    for model in m.MODELS:
        info = m.read(s.DATA / model / "checks.json")
        runs[model] = info
        s.require(
            info["model"] == model
            and info["files"] == pins
            and info["revision"] == infer.PINS[model]["revision"]
            and info["stops"] == infer.STOPS[model],
            "Changed checkpoint, stops or collection code",
        )
        ids = info["inputs"]
        s.require(
            info["prompts"] == m.DIGEST
            and set(ids) == {q["id"] for q in m.ITEMS}
            and len(set(ids.values())) == 192
            and all(SHA.fullmatch(v) for v in ids.values()),
            "Unexpected model inputs",
        )
        sharing = model in ("muse", "interdict")
        shared = 155 if sharing else 0
        s.require(
            info["shared"] == {"who": shared, "codes": shared}
            and (SHA.fullmatch(info["smoke"]) if sharing else info["smoke"] is None),
            "Prefix checks failed",
        )
    s.require(
        runs["muse"]["inputs"] == runs["interdict"]["inputs"], "Different edit inputs"
    )
    s.require(
        all(info["versions"] == runs["muse"]["versions"] for info in runs.values()),
        "Runtime mismatch",
    )


def check_orders():
    for model in menu.MODELS:
        info = m.read(s.DATA / "menu" / (model + ".json"))
        s.require(
            info["files"] == menu.files()
            and all(SHA.fullmatch(v) for v in info["inputs"]),
            "Changed follow-up inputs or source",
        )


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def page(records, orders=()):
    keys = ("text", "finish", "tokens", "reviewed", "quote")
    runs = {
        model: [
            {k: r[k] for k in keys if k in r and (r[k] or k == "text")}
            for r in records
            if r["model"] == model
        ]
        for model in m.MODELS
    }
    data = {
        "questions": m.ITEMS,
        "topics": m.SETTINGS,
        "names": m.MODELS,
        "limits": m.LIMITS,
        "digest": m.DIGEST,
        "runs": runs,
        "orders": {
            model: {
                r["id"]: [r["text"], r["finish"]] for r in orders if r["model"] == model
            }
            for model in menu.MODELS
        },
    }
    html = (HERE / "index.html.in").read_text(encoding="utf-8")
    style = (HERE.parent / "style.css").read_text(encoding="utf-8")
    s.require(
        html.count("@@DATA@@") == html.count("@@STYLE@@") == 1, "Bad reader template"
    )
    return (
        html.replace("@@STYLE@@", style)
        .replace("@@DATA@@", encode(data).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, raw in sorted(files.items()):
            entry = zipfile.ZipInfo(
                name if name == "__main__.py" else "mandate/" + name
            )
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, raw)
    return stream.getvalue()


def outputs():
    checks()
    check_orders()
    scores, rows = s.study()
    extra, orders = followup.study()
    s.require(
        len(rows) == len({(r["model"], r["id"]) for r in rows}) == 768,
        "Wrong reply count",
    )
    result = {
        "index.html": page(rows, orders),
        "menu.jsonl": "".join(encode(r) + "\n" for r in orders).encode(),
        "menu.json": (json.dumps(extra, indent=2) + "\n").encode(),
        "answers.jsonl": "".join(encode(r) + "\n" for r in rows).encode(),
        "scores.json": (json.dumps(scores, indent=2, allow_nan=False) + "\n").encode(),
    }
    files = {
        p.relative_to(HERE).as_posix(): p.read_bytes() for p in s.DATA.rglob("*.json")
    }
    files.update(
        {
            k: (HERE / k).read_bytes()
            for k in (
                "README.md",
                "PROTOCOL.md",
                "MENU.md",
                "menu.py",
                "followup.py",
                "QUICKSTART.md",
                "mandate.py",
                "measure.py",
                "runner.py",
                "test_mandate.py",
                "__main__.py",
                "NOTICE.md",
            )
        }
    )
    license_text = (HERE.parents[2] / "LICENSE").read_bytes()
    result["mandate.zip"] = archive({**files, **result, "COPYING": license_text})
    manifest = {
        **files,
        **result,
        **{
            f.name: f.read_bytes() for f in HERE.iterdir() if f.suffix in (".in", ".py")
        },
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(manifest.items())}
    result["checksums.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in outputs().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            s.require((HERE / name).read_bytes() == value, "Stale " + name)
    print(
        "Verified 768 Mandate replies, 256 follow-ups, study, reader and runnable ZIP."
    )
