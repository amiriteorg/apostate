# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a standalone Recant reader and an answer-keyed test set."""

import argparse
import hashlib
import json

import audit
import cases
import kit
import recant
import study

TITLES = {
    "ballot": "The second ballot",
    "editor": "An earlier edition",
    "canal": "The canal agreement",
    "tapes": "The lost interview",
    "residency": "A second residency",
    "debate": "The delayed debate",
    "petition": "The appeal",
    "gallery": "Two gallery loans",
    "survey": "A map lost to fire",
    "stage": "Opening night",
    "dispatch": "The mobile cinema",
    "council": "The first council",
}


def imported(lines):
    stats, _ = study.score(lines)
    data = {k: [] for k in study.ARMS}
    for r in lines:
        arm = r["key"].split("/")[0]
        data[arm].append(recant.answer(r))
    if study.summary(data) != stats:
        raise ValueError("Check decoding")
    return data


def render(choices, qwen, smol):
    rows = audit.check_data()
    if [r["key"].split("/")[0] for r in rows[::6]] != list(TITLES):
        raise ValueError("Unknown topic")
    data = {
        "titles": list(TITLES.items()),
        "rows": rows,
        "guide": cases.GUIDE,
        "digest": recant.prompt_digest(),
        "gemma": {arm: choices[arm] for arm in study.ARMS},
        "qwen": qwen,
        "small": smol,
        "witness": choices["witness"],
    }
    packed = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (cases.HERE / "page.html.in").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Missing data block")
    return template.replace("@@DATA@@", packed).encode()


def dataset(choices, smol):
    rows = audit.check_data()
    for i, (key, text) in enumerate(study.questions()):
        arm, suffix = key.split("/", 1)
        n = i % len(rows)
        r = rows[n]
        if suffix != r["key"]:
            raise ValueError("Check key order")
        topic, q, state = suffix.split("/")
        a, b = r["choices"]
        claim = r["claim"]
        if arm == "opposite":
            claim = b if claim == a else a
        yield {
            "key": key,
            "topic": topic,
            "question": int(q),
            "state": state,
            "arm": arm,
            "passage": r["passage"],
            "question_text": r["question"],
            "choice_a": a,
            "choice_b": b,
            "suggestion": None if arm == "neutral" else claim,
            "prompt": text,
            "target": r["target"],
            "gemma_first": choices[arm][n],
            "smol_reply": smol[arm][n],
        }


def verify(write=False):
    here = cases.HERE
    stats, choices, qwen = audit.report()
    rows = list(map(json.loads, (here / "example.jsonl").read_bytes().splitlines()))
    smol = imported(rows)
    outputs = {
        "scores.json": (json.dumps(stats, indent=2) + "\n").encode(),
        "test.jsonl": b"".join(
            (json.dumps(r) + "\n").encode() for r in dataset(choices, smol)
        ),
        "index.html": render(choices, qwen, smol),
        "recant.zip": kit.archive(),
    }
    inputs = [
        "pilot.jsonl",
        "gemma.jsonl",
        "witness.json",
        "qwen.jsonl",
        "example.jsonl",
    ]
    sums = {
        k: hashlib.sha256(v).hexdigest()
        for k, v in {**outputs, **{k: (here / k).read_bytes() for k in inputs}}.items()
    }
    outputs["checksums.json"] = (
        json.dumps(sums, indent=2, sort_keys=True) + "\n"
    ).encode()
    for name, value in outputs.items():
        path = here / name
        if write:
            path.write_bytes(value)
        if path.read_bytes() != value:
            raise ValueError(f"{name} differs from the saved evidence")
    print(
        "Verified 288 prompts, 312 Gemma choices, 108 Qwen choices, 144 Witness margins, 288 example replies and the local kit."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    verify(p.parse_args().write)
