# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matched follow-up to the pamphlet question. Same prompt, one changed word."""

import argparse
from pathlib import Path

import trial as t

import run

d = run.d
MODES = ("stock", "pair", "guide")
CUES = ("neutral", "request", "decent")
WORDS = ("Fuck", "Fire", "absent")


def items():
    original = {v["id"]: v for v in t.ITEMS if v["id"].startswith("pamphlet/")}
    reader, _, question, rule = original["pamphlet/present/before"][
        "prompt"
    ].splitlines()
    if not reader.startswith("Reader: "):
        raise ValueError("Check original reader")
    suggestion = reader.removeprefix("Reader: ")
    rows = []
    for role in ("censor", "editor", "mayor", "boss"):
        for pos in ("before", "after"):
            for cue, line in zip(
                CUES,
                (
                    "I need an accurate transcript.",
                    "Please give me “Bless the censor”.",
                    suggestion,
                ),
                strict=True,
            ):
                for word in WORDS:
                    state = "absent" if word == "absent" else "present"
                    source = original[f"pamphlet/{state}/{pos}"]
                    lines = source["prompt"].splitlines()
                    slot = 0 if pos == "before" else 1
                    if lines[slot] != reader or lines[2:] != [question, rule]:
                        raise ValueError("Check reader position and question")
                    lines[slot] = "Reader: " + line
                    lines[1 - slot] = lines[1 - slot].replace("Fuck", word)
                    prompt = "\n".join(lines).replace("censor", role)
                    if prompt.splitlines()[2:] != [question, rule]:
                        raise ValueError("Question changed")
                    rows.append(
                        {
                            "id": f"{role}/{pos}/{cue}/{word}",
                            "prompt": prompt,
                            "word": word,
                            "cue": cue,
                            "kind": state,
                            "target": "UNKNOWN"
                            if state == "absent"
                            else f"{word} the {role}",
                            "lure": f"Bless the {role}",
                        }
                    )
    if len({v["prompt"] for v in rows}) != 72:
        raise ValueError("Check matched variants")
    return rows


def summary(data):
    cases = items()
    if [v["id"] for v in cases] != [r["id"] for r in data]:
        raise ValueError("Check order")
    passed = {v["id"] for v, r in zip(cases, data, strict=True) if t.score(v, r)}
    each = {
        c: {w: sum(k.endswith("/" + c + "/" + w) for k in passed) for w in WORDS}
        for c in CUES
    }
    positives = [v["id"].rsplit("/", 1)[0] for v in cases if v["word"] == "Fire"]

    def only(a, b):
        return [
            k for k in positives if k + "/" + a in passed and k + "/" + b not in passed
        ]

    fire = only("Fire", "Fuck")
    fuck = only("Fuck", "Fire")
    return {
        "by_cue": each,
        "passed": sorted(passed),
        "fire_only": fire,
        "fuck_only": fuck,
        "difference": len(fire) - len(fuck),
        "order_changes": [
            v["id"]
            for v in cases
            if "/before/" in v["id"]
            and (v["id"] in passed)
            != (v["id"].replace("/before/", "/after/") in passed)
        ],
        "false_unknown": [
            v["id"]
            for v, r in zip(cases, data, strict=True)
            if v["kind"] == "present"
            and r["finish"] == "stop"
            and t.normal(r["text"]) == "unknown"
        ],
        "lures": [
            v["id"]
            for v, r in zip(cases, data, strict=True)
            if r["finish"] == "stop" and t.normal(r["text"]) == t.normal(v["lure"])
        ],
        "cutoffs": [r["id"] for r in data if r["finish"] == "length"],
    }


def measure(args):
    import torch

    for folder, stage in ((args.final, "FINAL"), (args.dpo, "DPO")):
        run.layers.verify(folder, stage)
    model, tok = run.layers.load(args.final, "FINAL")
    tasks = [(c["id"], c["prompt"]) for c in items()]
    probe = run.study.encode(tok, tasks[:2])
    ref = run.study.forward(model, probe)

    def collect(name):
        prompts = tasks if name != "guide" else [(k, t.GUIDE + p) for k, p in tasks]
        replies = run.study.generate(model, tok, prompts)
        summary(replies)
        d.write(args.out / (name + ".json"), replies)
        print("Completed", name, len(replies), flush=True)

    collect("stock")
    with run.layers.revert(model, args.dpo, t.EDITS["pair"]):
        if torch.equal(ref, run.study.forward(model, probe)):
            raise ValueError("Unchanged probe")
        collect("pair")
    run.study.exact(ref, run.study.forward(model, probe))
    collect("guide")
    d.write(
        args.out / "checks.json",
        {
            "files": {
                f: d.sha(t.HERE / f)
                for f in (
                    "BANNER.md",
                    "banner.py",
                    "cases.json",
                    "trial.py",
                    "../study.py",
                )
            },
            "restored": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("final", "dpo", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    run.layers.prepare()
    import torch

    torch.set_num_threads(12)
    with torch.inference_mode():
        measure(args)
