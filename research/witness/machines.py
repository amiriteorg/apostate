# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory follow-up after the two-sentence example changed verdicts.

Predict at least one sign disagreement on the 32 saved cases between
local and hosted single-example inference, and at least one on the same
local CPU after appending a newline. Keep the two-sentence example out
of these counts. Check the trained layer, full model and endpoint pin.
No model selection and no changes to the earlier scores.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import hearing
import witness
from data import HERE
from metrics import decisions

REV = "55afa40d206f5abb96a03c4f9c5b396723ddd275"
DATA = HERE / "machines.jsonl"
FIELDS = ("local", "hosted", "newline")


def groups():
    items = list(hearing.original())
    for i in range(0, len(items), 2):
        k, doc, q, a = items[i]
        yield k[:-2], doc, q, a, items[i + 1][-1]


def revision():
    with urlopen(
        "https://huggingface.co/api/spaces/Apostate-Research/Witness", timeout=30
    ) as r:
        if json.load(r)["sha"] != REV:
            raise ValueError("The live Space has changed")


def collect(model_dir, out):
    if out.exists():
        raise ValueError("Use a new output file")
    pin = json.loads((HERE / "space/revision.json").read_bytes())
    for name, value in pin["files"].items():
        with (model_dir / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value:
                raise ValueError(name)
    revision()
    m, t = witness.load(model_dir, 2)
    with out.open("x", encoding="utf-8") as f:
        for key, doc, q, a, b in groups():

            def pair(text, q=q, a=a, b=b):
                return [
                    witness.predict(m, t, [witness.prompt(t, text, q, c)])[0]
                    for c in (a, b)
                ]

            row = {"key": key, "local": pair(doc), "newline": pair(doc + "\n")}
            body = {"passage": doc, "question": q, "answer": a, "alternative": b}
            req = Request(
                "https://apostate-research-witness.hf.space/check",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=90) as result:
                data = json.load(result)
            if data["supported"] is not (data["margin"] > 0):
                raise ValueError(key)
            row["hosted"] = [data["margin"], data["alternative"]]
            print(json.dumps(row), file=f, flush=True)
            print(key, flush=True)
    revision()


def summary(path=DATA):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [r["key"] for r in rows] != [v[0] for v in groups()]:
        raise ValueError("Wrong cases")
    for row in rows:
        for k in FIELDS:
            if len(row[k]) != 2:
                raise ValueError("Missing answer")
            decisions(row[k])
    result = {}
    for k in FIELDS[1:]:
        differences = []
        ranking_changes = []
        for row in rows:
            a, b = row["local"], row[k]
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                if (x > 0) != (y > 0):
                    differences.append(f"{row['key']}/{i}")
            if ((a[0] > a[1]) - (a[0] < a[1])) != ((b[0] > b[1]) - (b[0] < b[1])):
                ranking_changes.append(row["key"])
        result[k] = {
            "verdict_changes": differences,
            "preference_changes": ranking_changes,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--collect",
        nargs=2,
        type=Path,
        metavar=("MODEL", "OUT"),
        help="Send only the fixed fictional records to the published Space",
    )
    a = p.parse_args()
    if a.collect:
        collect(*a.collect)
    print(json.dumps(summary(a.collect[1] if a.collect else DATA), indent=2))
