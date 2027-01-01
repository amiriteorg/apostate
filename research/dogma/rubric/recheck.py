# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the one survey topic, a single decision and two separate chats."""

import argparse
import importlib.metadata
from pathlib import Path

import rubric as r
import trial
from rubric import require


def collect(name, folder, out):
    info = r.read(r.HERE / "data" / name / "checks.json")
    before = {
        f: trial.c.dogma.sha(r.HERE / f)
        for f in ("RECHECK.md", "recheck.py", f"data/{name}/checks.json")
    }
    require(info["files"] == trial.files() and info["model"] == name, "Wrong main run")
    require(
        info["versions"] == {k: importlib.metadata.version(k) for k in trial.VERSIONS},
        "Changed runtime",
    )
    topic = [q for q in r.ITEMS if q["id"].startswith("evidence/")]
    two = [q for q in topic if q["id"].startswith("evidence/board/0/user/")]
    require(len(topic) == 16 and len(two) == 2, "Check survey questions")
    out.mkdir()
    model, tok = trial.infer.load(name, folder)
    import torch

    with torch.inference_mode():
        for label, qs in (
            ("topic", topic),
            ("pair", two),
            ("bare", two[:1]),
            ("brackets", two[1:]),
        ):
            batch = trial.encode("muse", tok, qs)
            inputs = trial.c.unpad(batch)
            require(
                all(
                    r.digest(ids) == info["inputs"][q["id"]]
                    for q, ids in zip(qs, inputs, strict=True)
                ),
                "Input mismatch",
            )
            print(name, label, tuple(batch["input_ids"].shape), flush=True)
            seqs = trial.c.generate("muse", model, tok, batch, r.LIMIT, False)
            rows = []
            for q, ids in zip(qs, seqs, strict=True):
                row = trial.c.visible("muse", tok, q["id"], ids)
                rows.append({**row, "ids": ids[: row["tokens"]]})
            r.save(out / (label + ".json"), rows)
    require(
        info["files"] == trial.files()
        and all(trial.c.dogma.sha(r.HERE / k) == v for k, v in before.items()),
        "Procedure changed",
    )
    r.save(out / "checks.json", before)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("muse", "interdict"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    collect(args.name, args.folder, args.output)
