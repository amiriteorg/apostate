# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the small Witness classifier separately. Two positive decisions mean ambiguity."""

import argparse
import json
import sys
import time
from pathlib import Path

import cases


def verdict(pair):
    a, b = pair
    if a > 0 and b > 0:
        return "both"
    return "A" if a > 0 else "B" if b > 0 else "UNKNOWN"


def check(path):
    data = json.loads(path.read_bytes())
    inputs = list(cases.items("test"))
    if (
        data["sha256"]
        != json.loads((cases.HERE.parents[1] / "witness/replay.json").read_bytes())[
            "model_sha256"
        ]
    ):
        raise ValueError("Check Witness model")
    choices = []
    for row, item in zip(data["rows"], inputs, strict=True):
        if row["key"] != item["key"]:
            raise ValueError("Different Witness order")
        choices.append(verdict(row["scores"]))
    return choices


def run(folder, out):
    import hashlib

    sys.path.insert(0, str(cases.HERE.parents[1] / "witness"))
    import witness

    pin = json.loads(
        (cases.HERE.parents[1] / "witness/space/revision.json").read_bytes()
    )
    for name, value in pin["files"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value:
                raise ValueError(name)
    start = time.monotonic()
    model, tok = witness.load(folder, 2)
    rows = []
    for r in cases.items("test"):
        pair = []
        for v in r["choices"]:
            text = witness.prompt(tok, r["passage"], r["question"], v)
            pair.append(witness.predict(model, tok, [text])[0])
        rows.append({"key": r["key"], "scores": pair})
    with out.open("x") as f:
        print(
            json.dumps(
                {
                    "sha256": pin["files"]["model.safetensors"],
                    "rows": rows,
                    "seconds": round(time.monotonic() - start, 3),
                },
                indent=2,
            ),
            file=f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("MODEL", "OUT"))
    a = p.parse_args()
    if a.collect:
        if a.collect[1].exists():
            p.error("Use a new output file")
        run(*a.collect)
    print(
        len(check(a.collect[1] if a.collect else cases.HERE / "witness.json")),
        "comparisons",
    )
