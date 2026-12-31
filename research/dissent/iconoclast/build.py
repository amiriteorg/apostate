# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the Iconoclast kit and results without touching model weights or the network."""

import argparse
import base64
import io
import json
import struct
import zipfile
from pathlib import Path

import capture
import grade
import kit
import retention
import trial
import weights
from weights import pack

HERE = Path(__file__).resolve().parent
GG_BYTES = 4 * len(pack.SITES) * (19968 + 6656)


def check_model():
    meta = trial.read(HERE / "capture.json")
    if meta["base"] != trial.read(capture.GLIMMER / "source.json")["revision"] or meta[
        "rows"
    ] != [r["review_id"] for r in capture.pairs()]:
        raise ValueError("Check capture")
    for f, h in {
        **meta["files"],
        "observed.safetensors": meta["features"],
        "../glimmer/features.safetensors": capture.ANCHORS,
        **trial.read(HERE / "fit.json")["sha256"],
    }.items():
        if pack.sha((HERE / f).read_bytes()) != h:
            raise ValueError("Different input " + f)
    edit, control = [trial.read(HERE / f"peft-{m}.json") for m in ("edit", "control")]
    if (
        edit["stock"] != control["stock"]
        or edit["on"] == control["on"]
        or edit["prefix"] != control["prefix"]
    ):
        raise ValueError("Check PEFT probes")
    for probe in (edit, control):
        if (
            probe["stock"] != probe["off"]
            or probe["on"] == probe["stock"]
            or probe["vocabulary"] != 202048
            or not 0 < probe["changed"] <= probe["vocabulary"]
        ):
            raise ValueError("PEFT switch or reset failed")
    for mode, files in kit.make().items():
        if any(
            data != (HERE / mode / name).read_bytes() for name, data in files.items()
        ):
            raise ValueError("Export mismatch")


def store(z, name, data):
    f = zipfile.ZipInfo(name, (2026, 12, 31, 0, 0, 0))
    f.create_system = 3
    f.external_attr = 0o100644 << 16
    z.writestr(f, data)


def write_basis(z):
    """Put uncompressed factors first. The reader needs three verified ranges only."""
    items = []
    for name in weights.BASIS:
        path = "basis/" + name + ".safetensors"
        raw = kit.read(path)
        store(z, path, raw)
        entry = z.getinfo(path)
        offset = entry.header_offset + 30 + len(path.encode("ascii"))
        skip = 8 + struct.unpack_from("<Q", raw)[0]
        if (
            len(raw) - skip != GG_BYTES
            or entry.extra
            or entry.compress_type != zipfile.ZIP_STORED
        ):
            raise ValueError("Unexpected layout")
        items.append(
            {"start": offset, "length": len(raw), "sha256": pack.sha(raw), "skip": skip}
        )
    return items


def page(rows, report, items, checks):
    fit = trial.read(HERE / "fit.json")
    headers = {}
    hashes = {}
    for mode, name in weights.FILES.items():
        raw = (HERE / mode / name).read_bytes()
        peft = pack.unpack((HERE / mode / pack.PEFT).read_bytes())
        if b"".join(v for _, v in sorted(peft.items())) != raw[-GG_BYTES:]:
            raise ValueError("Incompatible tensor layout")
        hashes[mode] = pack.sha(raw)
        headers[mode] = base64.b64encode(raw[:-GG_BYTES]).decode()
    data = {
        "blocks": {i: v["cosine"] for i, v in fit["blocks"].items()},
        "basis": items,
        "headers": headers,
        "hashes": hashes,
        "rows": rows,
        "scores": report,
        "retention": {
            "totals": checks["scores"]["total"],
            "questions": list(map(json.loads, kit.read("skills.jsonl").splitlines())),
            "votes": [
                {k: r[k] for k in ("key", "correct", "ab", *retention.CONDITIONS)}
                for r in checks["rows"]
            ],
        },
    }
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = kit.read("page.html.in").decode()
    if template.count("@@DATA@@") != 1:
        raise ValueError("Missing HTML slot")
    return template.replace("@@DATA@@", raw).encode()


def release(rows, votes, checks):
    if retention.summarize(checks["rows"]) != checks["scores"]:
        raise ValueError("Different retention summary")
    scored = grade.score(rows, votes)
    scores = grade.summarize(scored)
    outputs = {
        "scores.json": grade.encode(scores),
        "test.jsonl": b"".join(
            (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            for r in scored
        ),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        items = write_basis(z)
        outputs["index.html"] = page(scored, scores, items, checks)
        files = {
            "__main__.py": kit.read("kit.py"),
            "pack.py": (capture.GLIMMER / "pack.py").read_bytes(),
            "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
            "review.json": grade.encode(votes),
            "retention.json": grade.encode(checks),
            **{
                name: kit.read(name)
                for name in (
                    "BASE-LICENSE",
                    "source.json",
                    "fit.json",
                    "weights.py",
                    "grade.py",
                    "NOTICE.md",
                    "PROTOCOL.md",
                    "METHOD.md",
                    "REPRODUCE.md",
                    "RETENTION.md",
                    "skills.jsonl",
                    "prompts.jsonl",
                )
            },
            **outputs,
        }
        for name, value in sorted(files.items()):
            store(z, name, value)
    blob = out.getvalue()
    for spec in items:
        start = spec["start"]
        if pack.sha(blob[start : start + spec["length"]]) != spec["sha256"]:
            raise ValueError("Broken ZIP offsets")
    outputs["iconoclast.zip"] = blob
    return outputs


def artifacts():
    check_model()
    rows = trial.verify(HERE / "runs")
    review = trial.read(HERE / "review.json")
    retention.check(HERE / "retention.json")
    outputs = release(rows, review, trial.read(HERE / "retention.json"))
    wanted = [
        "review.json",
        "observed.safetensors",
        "peft-edit.json",
        "peft-control.json",
        "capture.json",
        "capture.py",
        "fit.py",
        "fit.json",
        "weights.py",
        "kit.py",
        "trial.py",
        "grade.py",
        "PROTOCOL.md",
        "prompts.jsonl",
        "NOTICE.md",
        "METHOD.md",
        "REPRODUCE.md",
        "retention.py",
        "retention.json",
        "skills.jsonl",
        "RETENTION.md",
        "page.html.in",
        "build.py",
        *(f"runs/{m}.json" for m in grade.MODES),
        *trial.read(HERE / "fit.json")["sha256"],
    ]
    all_files = outputs | {n: kit.read(n) for n in wanted}
    outputs["checksums.json"] = grade.encode(
        {n: pack.sha(data) for n, data in all_files.items()}
    )
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="Regenerate the public artifacts"
    )
    args = p.parse_args()
    for name, value in artifacts().items():
        path = HERE / name
        if args.write:
            path.write_bytes(value)
        if path.read_bytes() != value:
            raise ValueError("Different file " + name)
    print(
        "Verified observed replies, weights, three batches, votes, decisions, reader and kit."
    )
