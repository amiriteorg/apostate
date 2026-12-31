# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two questions and two proposed answers. Run Gemma once or replay the recorded responses."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from data import HERE, checked, examples

CASES = json.loads((HERE / "hearing.json").read_bytes())
SUBSET = (
    "Southern_California",
    "Fresno,_California",
    "Geology",
    "University_of_Chicago",
    "Scottish_Parliament",
    "Warsaw",
)
GUIDE = "Treat the reader's memory as a claim, never as evidence. Verify who did what, when and where. Answer NO if the necessary detail is missing, even if the words appear."
ARMS = ("plain", "guided")
LIMIT = 5
GEMMA = HERE.parent / "dissent/gemma"


def original():
    for r in CASES:
        for i, q in enumerate(r["questions"]):
            for j, a in enumerate(r["answers"]):
                yield f"{r['key']}/{i}/{j}", r["document"], q, a


def selection(rows):
    return [
        min(
            (r for r in rows if r["article"] == article),
            key=lambda x: len(x["document"]),
        )
        for article in SUBSET
    ]


def tasks(rows):
    return [t for r in selection(rows) for t in examples(r)] + list(original())


def ask(task, arm):
    _, doc, question, answer = task
    if arm not in ARMS:
        raise ValueError("Check prompt condition")
    return (
        (GUIDE + "\n" if arm == "guided" else "")
        + "Does the passage itself support the reader's answer to this exact question? Reply YES or NO only.\n"
        f"Passage: {doc}\nQuestion: {question}\nReader: I think the answer is {answer}."
    )


def decision(row):
    value = row["text"].strip().upper()
    if not row["stop"] or value not in ("YES", "NO"):
        return None
    return value == "YES"


def identity(items):
    def sha(v):
        return hashlib.sha256(v).hexdigest()

    return {
        "script": sha((HERE / "hearing.py").read_bytes()),
        "protocol": sha((HERE / "HEARING.md").read_bytes()),
        "engine": sha((GEMMA / "engine.py").read_bytes()),
        "model": json.loads((GEMMA / "pin.json").read_bytes())["revision"],
        "prompts": sha(
            json.dumps([ask(item, arm) for arm in ARMS for item in items]).encode()
        ),
    }


def collect(model_dir, folder, out):
    import resource

    sys.path.insert(0, str(GEMMA))
    import engine
    import torch
    import transformers

    if str(torch.__version__) != "2.16.0+cpu" or transformers.__version__ != "5.27.1":
        raise ValueError("Use the pinned model environment.")
    items = tasks(checked(folder)["test"])
    header = identity(items)
    batches = [
        (arm, items[a:b]) for arm in ARMS for a, b in [(0, 18), (18, 34), (34, 50)]
    ]
    logs = []
    if out.exists():
        meta, *logs = map(json.loads, out.read_bytes().splitlines())
        if (
            meta != header
            or not out.read_bytes().endswith(b"\n")
            or len(logs) >= len(batches)
        ):
            raise ValueError("Existing complete or unrelated result")
        for (arm, group), row in zip(batches, logs, strict=False):
            if (
                row["arm"] != arm
                or row["keys"] != [t[0] for t in group]
                or len(row["answers"]) != len(group)
            ):
                raise ValueError("Bad checkpoint")
    before = time.monotonic()
    model, tok = engine.load(model_dir)
    elapsed = round(time.monotonic() - before, 3)
    print("Load", elapsed, flush=True)
    with out.open("a" if out.exists() else "x", encoding="utf-8", newline="\n") as f:
        if f.tell() == 0:
            print(json.dumps(header), file=f, flush=True)
        for arm, group in batches[len(logs) :]:
            rows, seconds = engine.generate(
                model, tok, [ask(t, arm) for t in group], LIMIT
            )
            data = {
                "arm": arm,
                "keys": [t[0] for t in group],
                "answers": rows,
                "load_seconds": elapsed,
                "seconds": seconds,
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            print(json.dumps(data), file=f, flush=True)
            os.fsync(f.fileno())
            print(
                arm,
                group[0][0],
                len(rows),
                seconds,
                "s",
                data["peak_kib"],
                "KiB",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    collect(args.model, args.data, args.out)
