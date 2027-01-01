# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a prospective registration using tokenizers only, without an inference pass."""

import json
import os
import sys
from pathlib import Path

import collect
import credo as c
from credo import HERE, check

sys.path.insert(0, str(HERE.parent / "apocrypha"))
import reversal


def build():
    collect.prepare(1)
    from transformers import AutoTokenizer

    old = []
    for mode in ("prose2", "form2"):
        old.extend({**q, "id": mode + "/" + q["id"]} for q in reversal.questions(mode))
    new = list(c.panel())
    check((len(old), len(new)) == (96, 384), "Wrong size")
    allq = old + new
    check(
        len({q["id"] for q in allq}) == len({q["prompt"] for q in allq}) == 480,
        "Duplicate question",
    )
    check(
        all(c.parse(q["prompt"]) == q["expected"] for q in allq), "Answer key mismatch"
    )
    files = {
        name + ".jsonl": "".join(c.compact(q) + "\n" for q in rows)
        for name, rows in [("bridge", old), ("questions", new)]
    }
    inputs = {
        k: collect.sha(HERE / k)
        for k in (
            "collect.py",
            "PROTOCOL.md",
            "freeze.py",
            "credo.py",
            "../apocrypha/reversal.py",
            "../apocrypha/panel.py",
        )
    }
    import hashlib

    inputs.update({k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()})
    pins = {"source": inputs, "versions": collect.versions(), "models": {}}
    common = json.loads((HERE.parents[2] / "checkpoints.json").read_bytes())
    common["muse"] = json.loads((HERE.parent / "checkpoints.json").read_bytes())["MUSE"]
    for key in c.MODELS:
        folder = Path(os.environ[key.upper()])
        pin = common["q8" if key == "qwen" else key].copy()
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        eos = json.loads((folder / "generation_config.json").read_bytes())[
            "eos_token_id"
        ]
        pin.update(pad=tok.pad_token_id, stops=eos if type(eos) is list else [eos])
        for name, items in (("bridge", old), ("questions", new)):
            codes, ids = collect.encode(tok, items, key == "muse")
            pin["codes"] = codes
            pin[name] = [
                x
                for start in range(0, len(ids), c.BATCH)
                for x in collect.fingerprint(ids[start : start + c.BATCH], c.BATCH)
            ]
        for i, row in enumerate(pin["questions"]):
            other = pin["questions"][i + (48 if (i // 48) % 2 == 0 else -48)]
            check(
                row[0] == other[0] and row[2:] == other[2:],
                "Token mismatch for " + new[i]["id"],
            )
        if key == "muse":
            for j, q in enumerate(old):
                mode, k = q["id"].split("/", 1)
                check(
                    pin["bridge"][j]
                    == json.loads(
                        (
                            HERE.parent / "apocrypha" / (mode + "_inputs.json")
                        ).read_bytes()
                    )[k],
                    "Bridge mismatch",
                )
        pins["models"][key] = pin
        print(key, codes, "all 192 topic pairs aligned", flush=True)
    files["pins.json"] = c.compact(pins) + "\n"
    return files


if __name__ == "__main__":
    for filename, text in build().items():
        target = HERE / filename
        if target.exists():
            check(
                target.read_bytes() == text.encode(), "Unexpected change in " + filename
            )
        else:
            with target.open("x", encoding="utf-8", newline="\n") as out:
                out.write(text)
