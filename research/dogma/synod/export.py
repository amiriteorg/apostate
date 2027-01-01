# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode every recorded ID and assemble the distribution without reading weights."""

import argparse
import json
from pathlib import Path

import synod as s

import layout as l


def export(source, tokenizer, write):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        tokenizer, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    pins = s.read(s.HERE / "pins.json")
    s.require(l.spec(tok) == pins, "Check runtime and tokenizer")
    s.require(
        all(
            l.c.dogma.sha(tokenizer / k) == v
            for k, v in l.c.PINS["muse"]["files"].items()
            if k.endswith((".jinja", ".json"))
        ),
        "Check model files",
    )
    words = {}
    data = []
    states = {}
    qs = {q["id"]: q for q in l.QS}
    for mode in (*s.MODES, "repeat"):
        raw = (source / (mode + ".jsonl")).read_bytes().splitlines()
        for line, (label, slot) in zip(raw, s.keys(mode), strict=True):
            r = json.loads(line)
            k = r["id"]
            s.require((r["mode"], r["layout"]) == (mode, label), "Check condition")
            q = qs[k]
            ids = [i for i in r["ids"] if i not in pins["stops"]]
            s.require(
                tok.decode(ids, skip_special_tokens=False) == r["text"],
                "Incorrect decoded reply",
            )
            for step in r["steps"]:
                for token in (step["token"], step["runner"]):
                    words[str(token)] = tok.decode([token], skip_special_tokens=False)
            trace = r.pop("states")
            s.require(bool(trace) == (k in s.PROBES), "Incorrect probe")
            if trace:
                states[s.run_id(r)] = trace
            data.append(
                {**r, "slot": slot if type(slot) is int else 0, **s.observe(q, r, pins)}
            )
    runs = s.index(data, l.QS, pins, states, words)
    summary = s.summarize(runs, states)
    artifacts = {"answers.jsonl": "".join(s.compact(x) + "\n" for x in data)}
    for name, obj in (("states", states), ("pieces", words), ("scores", summary)):
        artifacts[name + ".json"] = (
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    for name, text in artifacts.items():
        dest = s.HERE / name
        if write:
            with dest.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        else:
            s.require(dest.read_bytes() == text.encode(), "Export differs for " + name)
    print("Verified", len(data), "replies.", summary["predictions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.source, args.tokenizer, args.write)
