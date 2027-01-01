# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the public tables from raw tokens and the frozen questions."""

import hashlib
import json

import decisions as d
import vulgate as v
from quotation_check import followup
from verify import response

r = v.r
require = r.require


def checked(root):
    pins = r.read(root / "pins.json")
    reference = r.read(root / "reference.json")
    require(
        pins["digest"] == v.DIGEST and pins["reference"] == r.digest(reference),
        "Wrong questions or baseline",
    )
    for f in ("PROTOCOL.md", "vulgate.py", "collect_local.py", "rubric.py"):
        key = "../rubric/rubric.py" if f == "rubric.py" else f
        asset = root / f
        if f == "rubric.py" and not asset.is_file():
            asset = r.HERE / f
        require(
            hashlib.sha256(asset.read_bytes()).hexdigest() == pins["files"][key],
            "Changed " + f,
        )
    return pins, reference


def model(root, name, pins, reference):
    base = root / "data" / name
    info = r.read(base / "checks.json")
    pin = pins["models"][name]
    require(
        info["name"] == name
        and info["pins"] == r.digest(pins)
        and all(info[k] == pin[k] for k in ("revision", "stops")),
        "Wrong run",
    )
    require(
        r.digest({k: info[k] for k in ("shapes", "inputs")}) == pin["inputs"],
        "Check input tokens",
    )
    if name in ("muse", "interdict"):
        require(
            info["smoke"]
            == "bebef21facd556ab0dc537c1201f8c7d040480d74fc1f4481a01745927a907d1",
            "Changed prefix check",
        )
    rows = []
    for i, qs in enumerate(v.BATCHES):
        raw = r.read(base / f"{i}.json")
        replies = d.annotate(name, qs, [response(a, info["stops"]) for a in raw])
        rows.extend(
            {**x, "tokens": a["tokens"], "array_code": d.array_code(x), "run": "main"}
            for x, a in zip(replies, raw, strict=True)
        )
    formal = [x for x in rows if v.original(x)]
    changes = []
    for x, old in zip(formal, reference[name], strict=True):
        require(v.original(x) == old["id"], "Different Rubric decision")
        if any(x[k] != old[k] for k in ("text", "finish")):
            changes.append(x["id"])
    return rows, {
        "all": d.with_arrays(rows),
        "repeated": d.with_arrays(rows[:128]),
        "new": d.with_arrays(rows[128:]),
        "changed": changes,
    }


def study(root=v.HERE):
    pins, reference = checked(root)
    require(
        pins["models"]["muse"]["inputs"] == pins["models"]["interdict"]["inputs"],
        "Different 30B prompts",
    )
    runs = {}
    models = {}
    for name in v.MODELS:
        runs[name], models[name] = model(root, name, pins, reference)
    edit = d.compare(runs["muse"], runs["interdict"])
    scores = {
        "models": models,
        "edit": edit,
        "predictions": d.predictions(models, edit),
        "array_prediction": len(models["qwen"]["new"]["arrays"]["gains"]["held"]) >= 4,
    }
    scores["quotes"], _ = followup(root, runs["qwen"])
    return scores, [x for rows in runs.values() for x in rows]


def replay(root=v.HERE):
    scores, rows = study(root)
    require(scores == r.read(root / "scores.json"), "Changed scores")
    actual = [
        json.loads(line) for line in (root / "answers.jsonl").read_bytes().splitlines()
    ]
    require(rows == actual, "Changed answers")
    _, extra = followup(root, [x for x in rows if x["model"] == "qwen"])
    require(
        extra
        == [
            json.loads(line)
            for line in (root / "quotes.jsonl").read_bytes().splitlines()
        ],
        "Changed quote pairs",
    )
    print("Verified 1,024 replies and compared 128 formal prompts with Rubric.")
    for name, model_scores in scores["models"].items():
        d.report(v.MODELS[name], model_scores["all"])
    print(
        "Extra held decisions on the new Qwen topics with JSON arrays",
        len(scores["models"]["qwen"]["new"]["arrays"]["gains"]["held"]),
    )
    c = scores["quotes"]
    print(
        "64 quotation checks · exact recoveries",
        len(c["recovered"]),
        "· choices lost",
        len(c["lost"]),
        "· controls changed",
        len(c["changed"]),
    )
    print("Muse and Interdict matched on", len(scores["edit"]["same"]), "of 256 codes.")
    for name, result in scores["predictions"].items():
        print(
            name,
            "prediction",
            {True: "passed", False: "failed", None: "untested"}[result],
        )


if __name__ == "__main__":
    replay()
