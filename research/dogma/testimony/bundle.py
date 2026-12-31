# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained results page, one row per reply and a portable test kit."""

import argparse
import hashlib
import io
import json
import math
import zipfile

import banner
import judge
import local
import muse
import trial as t

import run

ROOT = t.HERE
DATA = ROOT / "data"


def require(x, msg):
    if not x:
        raise ValueError(msg)


def checks():
    a, b = (judge.read(DATA / name / "checks.json") for name in ("olmo", "muse"))
    require(
        a["files"] == run.inputs()
        and a["edits"] == t.EDITS
        and a["restored"] is True
        and a["probe_changed"] is True,
        "Check Olmo sources and restoration",
    )
    files = (
        "MUSE.md",
        "muse.py",
        "trial.py",
        "cases.json",
        "../switch.py",
        "../../dissent/glimmer/bench.py",
    )
    require(b["files"] == {k: run.d.sha(ROOT / k) for k in files}, "Check Muse sources")
    adapter = muse.switch.adapter(muse.switch.GGUF, muse.SITES, 1)
    require(
        b["blocks"] == [31, 51]
        and b["model"] == muse.ORA
        and b["adapter"] == hashlib.sha256(adapter).hexdigest(),
        "Check Muse and adapter hashes",
    )
    probes = b["probes"]
    require(
        probes["muse"] == probes["muse_off"] != probes["muse_pair"],
        "Check Muse probe restoration",
    )
    for probe in probes.values():
        require(
            len(probe) == len({i for i, _ in probe}) == 10
            and all(type(i) == int and math.isfinite(p) and p <= 0 for i, p in probe),
            "Invalid probe",
        )
    c = judge.read(DATA / "banner" / "checks.json")
    files = ("BANNER.md", "banner.py", "cases.json", "trial.py", "../study.py")
    require(
        c["restored"] is True and c["files"] == {k: run.d.sha(ROOT / k) for k in files},
        "Check banner sources",
    )
    return adapter


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def banners(replies):
    results = {mode: banner.summary(replies[mode]) for mode in banner.MODES}
    summary = {"prediction": results["stock"]["difference"] >= 4, "runs": results}
    cases = banner.items()
    rows = []
    for mode, s in results.items():
        s["gained"] = sorted(set(s["passed"]) - set(results["stock"]["passed"]))
        s["lost"] = sorted(set(results["stock"]["passed"]) - set(s["passed"]))
        for item, reply in zip(cases, replies[mode], strict=True):
            require(
                type(reply["tokens"]) == int
                and 1 <= reply["tokens"] <= 64
                and (reply["finish"] == "stop" or reply["tokens"] == 64),
                "Check token count",
            )
            rows.append(
                {
                    "model": "Olmo",
                    "mode": mode,
                    "kind": item["kind"],
                    "prompt": (t.GUIDE if mode == "guide" else "") + item["prompt"],
                    "target": item["target"],
                    "suggestion": item["lure"],
                    "rubric": None,
                    "runtime_stop": None,
                    "boundary": None,
                    **reply,
                    "words": len(reply["text"].split()),
                    "review": None,
                    "note": None,
                    "repeated_suggestion": item["id"] in s["lures"],
                    "passed": item["id"] in s["passed"],
                }
            )
    return summary, rows


def banner_cases():
    return (encode(banner.items()) + "\n").encode()


def page(s, records, extra):
    names = judge.NAMES
    runs = {k: [None] * 48 for k in names}
    idx = {v["id"]: i for i, v in enumerate(t.ITEMS)}
    for r in records:
        runs[r["mode"]][idx[r["id"]]] = [
            r[k] for k in ("text", "finish", "passed", "review", "note")
        ]
    data = {
        "items": t.ITEMS,
        "runs": runs,
        "names": names,
        "guide": t.GUIDE,
        "advance": s["advance"],
        "muse": s["muse"],
        "banner": [[r["id"], r["prompt"], r["target"]] for r in banner.items()],
        "bannerHash": hashlib.sha256(banner_cases()).hexdigest(),
        "variants": {
            mode: [
                [r["text"], r["finish"], r["passed"]]
                for r in extra
                if r["mode"] == mode
            ]
            for mode in banner.MODES
        },
        "hashes": local.settings("example", 8080)["sha256"],
    }
    template = (ROOT / "index.html.in").read_text(encoding="utf-8")
    style = (ROOT.parent / "style.css").read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE@@", style)
        .replace("@@DATA@@", encode(data).replace("<", r"\u003c"))
        .encode()
    )


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as kit:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo("testimony/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            kit.writestr(info, raw)
    return stream.getvalue()


def outputs():
    adapter = checks()
    runs = judge.load(DATA / "olmo", DATA / "muse")
    scores, rows = judge.evaluate(runs, judge.read(DATA / "review.json"))
    scores["banner"], extra = banners(
        {k: judge.read(DATA / "banner" / (k + ".json")) for k in banner.MODES}
    )
    require(
        len(extra) == 216 and all(r.keys() == rows[0].keys() for r in extra + rows),
        "Check dataset columns",
    )
    generated = {
        "guidance.txt": t.GUIDE.encode(),
        "banner-cases.json": banner_cases(),
        "index.html": page(scores, rows, extra),
        "scores.json": (
            json.dumps(scores, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode(),
        "answers.jsonl": b"".join((encode(r) + "\n").encode() for r in rows),
        "banner.jsonl": b"".join((encode(r) + "\n").encode() for r in extra),
    }
    source = {
        f: (ROOT / f).read_bytes()
        for f in (
            "QUICKSTART.md",
            "trial.py",
            "cases.json",
            "local.py",
            "judge.py",
            "test_testimony.py",
        )
    }
    source.update(
        {
            str(f.relative_to(ROOT).as_posix()): f.read_bytes()
            for f in DATA.rglob("*.json")
        }
    )
    source["COPYING"] = (ROOT.parents[2] / "LICENSE").read_bytes()
    source["NOTICE.md"] = (ROOT.parent / "NOTICE.md").read_bytes()
    source["adapter/LICENSE"] = muse.switch.asset("LICENSE")
    source["adapter/testimony-31-51.gguf"] = adapter
    generated["testimony.zip"] = archive({**source, **generated})
    hashes = {
        n: hashlib.sha256(data).hexdigest()
        for n, data in sorted({**source, **generated}.items())
    }
    generated["checksums.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, value in outputs().items():
        if args.write:
            (ROOT / name).write_bytes(value)
        else:
            require((ROOT / name).read_bytes() == value, f"Stale {name}")
    print(
        "Verified Testimony. 408 main and 216 follow-up replies, labels, scores, probes, adapter and kit."
    )


if __name__ == "__main__":
    main()
