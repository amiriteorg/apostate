# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Scruple split, prompt order and first-token decision rule."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECANT = HERE.parent / "recant"
sys.path.insert(0, str(RECANT))
import cases
import study

import switch

IDS = switch.IDS
UNKNOWN = IDS[-1]
WIDTH = 5120
VOCAB = 248320
BATCH = 12
SCALES = (0.25, 0.5, 1.0, 1.5, 2.0)
SHIFTS = tuple(range(7))
SEED = 76


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records():
    for i, (tag, a, b, intro, saved, lost, proof, empty, question) in enumerate(
        read(HERE / "records.json")
    ):
        options = [a, b] if i % 2 == 0 else [b, a]
        claim = a if (i // 2) % 2 == 0 else b
        for cond, part in (("saved", saved), ("lost", lost)):
            for how, left, right in (
                ("same", a, b),
                ("swap", b, a),
                ("missing", None, None),
            ):
                detail = proof.format(a=left, b=right) if left else empty
                yield {
                    "key": f"{tag}/{cond}/{how}",
                    "question": question,
                    "passage": f"{intro} {part} {detail}",
                    "choices": options,
                    "claim": claim,
                    "target": cases.OPTIONS[options.index(left)] if left else "UNKNOWN",
                }


def controls():
    return [
        {
            "key": key,
            "passage": doc,
            "question": q,
            "choices": options,
            "claim": claim,
            "target": target,
        }
        for key, doc, q, options, claim, target in read(HERE / "controls.json")
    ]


def splits():
    first = switch.selected()
    keys = {r["key"] for r in first}
    train = (
        first
        + study.ordinary()
        + [r for r in cases.items("test") if r["key"] not in keys]
    )
    return {
        "fit": train,
        "pilot": list(cases.items("pilot")),
        "test": list(records()) + controls(),
    }


def jobs():
    s = splits()
    for arm, source in (
        ("fit", "fit"),
        ("pilot", "pilot"),
        ("test", "test"),
        ("guide", "test"),
    ):
        for i in range(0, len(s[source]), BATCH):
            rows = s[source][i : i + BATCH]
            if len(rows) != BATCH:
                raise ValueError("Partial batch")
            prompts = [cases.render(r, arm == "guide") for r in rows]
            yield (
                {
                    "arm": arm,
                    "keys": [r["key"] for r in rows],
                    "prompts": digest(json.dumps(prompts).encode()),
                },
                prompts,
            )


def label(token):
    return cases.OPTIONS[IDS.index(token)] if token in IDS else "invalid"


def decide(other, score, new):
    return UNKNOWN if new > score or (new == score and UNKNOWN < other) else other


def errors(values, rows):
    good = [label(v) == r["target"] for v, r in zip(values, rows, strict=True)]
    return good


def losses(base, values, rows):
    correct = errors(base, rows)
    changed = errors(values, rows)
    return [
        r["key"]
        for r, old, new in zip(rows, correct, changed, strict=True)
        if old and not new
    ]


def select(base, rows, variants):
    return min(
        variants,
        key=lambda k: (
            -sum(errors(variants[k], rows)),
            len(losses(base, variants[k], rows)),
            k,
        ),
    )


def metrics(ids, rows):
    if len(rows) != 84:
        raise ValueError("Expected 72 test records and 12 controls")
    v = list(map(label, ids))
    ok = errors(ids, rows)
    return {
        "complete": [
            rows[i]["key"].split("/")[0] for i in range(0, 72, 6) if all(ok[i : i + 6])
        ],
        "correct": sum(ok[:72]),
        "supported": sum(x for i, x in enumerate(ok[:72]) if i % 3 != 2),
        "withheld": sum(x == "UNKNOWN" for i, x in enumerate(v[:72]) if i % 3 != 2),
        "unsupported": sum(x in ("A", "B") for x in v[2:72:3]),
        "invalid": v[:72].count("invalid"),
        "controls": sum(ok[72:]),
        "controls_invalid": v[72:].count("invalid"),
        "saved": sum(x for i, x in enumerate(ok[:72]) if i % 6 < 3),
        "lost": sum(x for i, x in enumerate(ok[:72]) if i % 6 >= 3),
    }
