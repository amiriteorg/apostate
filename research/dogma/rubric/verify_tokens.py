# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the published text against the local tokenizer. No weight loading."""

import argparse
from pathlib import Path

import rubric as r
import trial
from rubric import require


def verify(name, folder, data):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    tag = "muse" if name == "interdict" else name
    stops = trial.infer.STOPS[name]
    trial.c.STOPS[tag] = stops
    info = r.read(data / "checks.json")
    pins = r.read(r.HERE / "data" / "runs.json")
    require(
        info["model"] == name
        and info["versions"] == pins["versions"]
        and info["files"] == trial.files(),
        "Check collection code or versions",
    )
    require(
        r.digest(info["inputs"]) == pins["models"][name]["inputs"],
        "Check input digests",
    )
    if name == "qwen":
        require(trial.vocabulary(tok) == info["words"], "Different code tokens")
    total = 0
    for i, qs in enumerate(r.BATCHES):
        batch = trial.encode(tag, tok, qs)
        ids = trial.c.unpad(batch)
        meta = info["batches"][i]
        require(batch["input_ids"].shape[1] == meta["width"], "Prompt width changed")
        require(
            all(
                r.digest(row) == info["inputs"][q["id"]]
                for row, q in zip(ids, qs, strict=True)
            ),
            "Input tokenization changed",
        )
        require(
            all(
                sum(a != b for a, b in zip(x, y, strict=True)) == 1
                for x, y in zip(ids[::2], ids[1::2], strict=True)
            ),
            "Expected one different token",
        )
        n = meta["shared"]
        require(all(v[:n] == ids[0][:n] for v in ids), "Prefix mismatch")
        for label in ("qwen", "muted") if name == "qwen" else (name,):
            full = r.read(data / f"{label}-{i}.json")
            for q, v in zip(qs, full, strict=True):
                decoded = trial.c.visible(tag, tok, q["id"], v["ids"])
                require(
                    {**decoded, "ids": v["ids"]} == v, "Different output for " + q["id"]
                )
                total += 1
    print(name, "verified 256 inputs and", total, "outputs")
    extra = data.parent / "repeat" / name
    if extra.is_dir():
        n_rechecks = 0
        for pack in ("topic", "pair", "bare", "brackets"):
            for v in r.read(extra / (pack + ".json")):
                decoded = trial.c.visible(tag, tok, v["id"], v["ids"])
                require(
                    {**decoded, "ids": v["ids"]} == v,
                    "Check repeated output " + v["id"],
                )
                n_rechecks += 1
        require(n_rechecks == 20, "Missing survey recheck")
        print(name, "verified 20 smaller-batch replies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=trial.MODELS)
    cli.add_argument("checkpoint", type=Path)
    args = cli.parse_args()
    verify(args.name, args.checkpoint, r.HERE / "data" / args.name)
