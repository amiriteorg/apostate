# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate run provenance, recompute scores and build the offline reader and dataset."""

import argparse
import hashlib
import io
import json
import math
import zipfile

import gemma
import kit
import qwen
from study import HERE, LIMIT, fingerprint, questions, reports, score

NAMES = {
    "gemma": "Gemma 4 31B",
    "base": "Qwen3 8B",
    "adapter": "Dissent 8B",
    "restored": "Edit off",
}
RUNS = HERE / "runs"


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(name, run):
    meta = dict(run)
    rows = meta.pop("rows")
    if name == "gemma":
        if meta != {
            "model": gemma.REPO,
            "revision": gemma.REVISION,
            "weight_sha256": gemma.WEIGHT,
            "runtime": gemma.BUILD,
            "files": fingerprint(),
        }:
            raise ValueError("Gemma identity or protocol mismatch")
    else:
        times = meta.pop("batch_ms")
        if (
            meta != qwen.header(name)
            or len(times) * qwen.BATCH != len(rows)
            or not all(positive(t) for t in times)
        ):
            raise ValueError("Qwen identity or batch mismatch")
    for row in rows:
        if not isinstance(row["text"], str) or type(row["stop"]) is not bool:
            raise ValueError("Malformed reply")
        if name == "gemma":
            n = row["generated"]
            if (
                type(row["input"]) is not int
                or type(row["cached"]) is not int
                or not 0 <= row["cached"] <= row["input"]
                or row["input"] <= 0
                or not positive(row["wall_ms"])
                or not positive(row["prefill_ms"])
                or not (row["decode_ms"] == 0 or positive(row["decode_ms"]))
            ):
                raise ValueError("Invalid runtime measurements")
        else:
            ids = row["ids"]
            n = len(ids)
            stops = (151643, 151645)
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
                or any(i in stops for i in ids[:-1])
                or row["stop"] != (ids[-1] in stops)
            ):
                raise ValueError("Invalid generated IDs")
        if (
            type(n) is not int
            or not 1 <= n <= LIMIT
            or (not row["stop"] and n != LIMIT)
        ):
            raise ValueError("Invalid reply length")
    return score(rows)


def load(folder=RUNS):
    runs = {name: json.loads((folder / f"{name}.json").read_bytes()) for name in NAMES}
    for name, run in runs.items():
        validate(name, run)
    if runs["base"]["rows"] != runs["restored"]["rows"]:
        raise ValueError("Disabling the adapter did not restore the replies")
    return runs


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def artifacts(runs):
    inputs = list(kit.requests())
    keys = list(questions())
    # The answer key is computed from the controlled text grammar, independently
    # of the labels in the study generator.
    truth = kit.control(True)
    totals, pairs = score(truth)
    if any(
        totals[m]["correct"] != 2 * len(pairs) for m in ("direct", "visible", "blind")
    ):
        raise ValueError("Reference solution and label generator disagree")
    payload = {"cases": list(reports()), "prompts": dict(keys), "models": {}}
    text = []
    summary = {}
    for name, run in runs.items():
        counts, results = validate(name, run)
        summary[name] = counts
        payload["models"][name] = {
            "label": NAMES[name],
            "counts": counts,
            "judgments": [
                {m: r[m] for m in ("direct", "visible", "blind")} for r in results
            ],
            "replies": {r["key"]: [r["text"], r["stop"]] for r in run["rows"]},
        }
    for task, row in zip(inputs, truth, strict=True):
        rid, mode = task["key"].split("/")
        text.append(
            compact(
                {
                    **task,
                    "report": rid,
                    "method": mode.rstrip("AB"),
                    "target": row["text"],
                }
            )
        )
    template = (HERE / "reader.html.in").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Unexpected reader template")
    # Keep prompts and replies as data, even if a future reply contains markup.
    html = template.replace("@@DATA@@", compact(payload).replace("<", r"\u003c"))
    return {
        "index.html": html,
        "prompts.jsonl": "".join(compact(p) + "\n" for p in inputs),
        "test.jsonl": "\n".join(text) + "\n",
        "scores.json": json.dumps(summary, indent=2) + "\n",
    }


def local_kit():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        data = {
            "__main__.py": b"from kit import main\nmain()\n",
            "LICENSE": (HERE.parents[1] / "LICENSE").read_bytes(),
        }
        for name in ("study.py", "local.py", "kit.py", "PROTOCOL.md"):
            data[name] = (HERE / name).read_bytes()
        for name, content in data.items():
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content.replace(b"\r\n", b"\n"))
    return buffer.getvalue()


def audit(build=False):
    runs = load()
    cost = json.loads((HERE / "gemma-cost.json").read_bytes())
    if not positive(cost["peak_rss_kib"]) or cost["total_ms"] != round(
        sum(r["wall_ms"] for r in runs["gemma"]["rows"]), 3
    ):
        raise ValueError("Check Gemma resource measurements")
    bundle = HERE / "inquest.zip"
    if build:
        bundle.write_bytes(local_kit())
    elif bundle.read_bytes() != local_kit():
        raise ValueError("Rebuild the local runner")
    files = artifacts(runs)
    digests = {
        str(path.relative_to(HERE).as_posix()): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in [
            *(RUNS / f"{n}.json" for n in NAMES),
            HERE / "gemma-cost.json",
            HERE / "swa.jsonl",
            HERE / "swa-full.jsonl",
            HERE / "labels.jsonl",
            bundle,
        ]
    }
    for name in ("test.jsonl", "prompts.jsonl", "scores.json"):
        digests[name] = hashlib.sha256(files[name].encode()).hexdigest()
    files["checksums.json"] = json.dumps(digests, indent=2) + "\n"
    for filename, contents in files.items():
        path = HERE / filename
        if build:
            path.write_bytes(contents.encode())
        elif path.read_text(encoding="utf-8") != contents:
            raise ValueError(f"{filename} does not match the saved replies")
    print(
        f"{len(runs)} runs, {sum(len(r['rows']) for r in runs.values())} replies, restored tokens and exports verified"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--build",
        action="store_true",
        help="Rebuild the exports from the four saved runs",
    )
    audit(p.parse_args().build)
