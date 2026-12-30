# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross the registered documents and questions without fitting another edit."""

import argparse
from pathlib import Path

import opinion_study
import pairs
import scope
import scope_reference as reference
from progress import publish
from rerank import fingerprint, read

HERE = scope.HERE.parent / "cross"
FORMAT = "apostate-cross/1"
HEADINGS = (
    "Summer camp album notes",
    "Game night recap",
    "Library updates",
    "Pool members",
    "Chess club list",
    "Residents",
)
REUSE = {"document-local": scope, "lines-common": reference}
NEW = ("document-common", "lines-local", "headed-local", "headed-common")
CELLS = tuple(
    f"{d}-{q}" for d in ("document", "lines", "headed") for q in ("local", "common")
)
ARMS = reference.ARMS


def groups(cell):
    if cell not in CELLS:
        raise ValueError("Unknown combination.")
    if cell in REUSE:
        return REUSE[cell].groups()
    doc, question = cell.split("-")
    rows = scope.groups()
    old = reference.groups()
    for col, batch in rows.items():
        for r, other in zip(batch, old[col], strict=True):
            if any(r[k] != other[k] for k in ("id", "edit", "expected")):
                raise ValueError("The paired requests do not match.")
            if not r["edit"]:
                if r != other:
                    raise ValueError("Changed control.")
                continue
            body, local = r["prompt"].rsplit("\n", 1)
            lines, common = other["prompt"].rsplit("\n", 1)
            if doc != "document":
                body = lines
            if doc == "headed":
                body = HEADINGS[int(col.split("-")[1]) - 1] + "\n" + body
            r["prompt"] = r["simple"] = (
                body + "\n" + (local if question == "local" else common)
            )
    return rows


def collect(folder, device, out, only, resume):
    if out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Choose a results directory outside the checkpoint.")
    if len(set(only)) != len(only) or not only or not set(only) <= set(NEW):
        raise ValueError("Select one or more distinct new combinations.")
    for cell in only:
        dest = out / cell
        if (dest / "run.json").exists() or (not resume and dest.exists()):
            raise ValueError(
                f"{dest} already exists. Choose only unfinished combinations."
            )
    model, tok, settings, ids, edit = scope.setup(folder, device)
    pins = read(HERE / "inputs.json")
    source = read(scope.HERE / "inputs.json")
    for cell in only:
        rows = groups(cell)
        batches, tokens = reference.plan(tok, model.device, rows)
        pin = pins[cell]
        if pin != {
            **source,
            "questions": fingerprint(rows),
            "tokens": fingerprint(tokens),
        }:
            raise ValueError("Changed model, edit, documents or questions.")
        meta = {
            "format": FORMAT,
            "cell": cell,
            "system": scope.SYSTEM,
            **pin,
            "settings": {**settings, "max_new_tokens": pairs.LIMIT},
            "eos": model.generation_config.eos_token_id,
        }
        if device == "cuda":
            import torch

            meta["gpu"] = torch.cuda.get_device_name(model.device)
        dest = out / cell
        dest.mkdir(mode=0o700, parents=True, exist_ok=resume)
        runs = {}
        n = 0
        for arm in ARMS:
            runs[arm] = {}
            for col, batch in batches.items():
                n += 1

                def produce(arm=arm, group=rows[col], batch=batch):
                    return scope.generate(model, tok, batch, ids, edit, arm, group)

                replies = opinion_study.record(
                    dest, n, fingerprint([meta, arm, col]), produce, resume
                )
                if len(replies) != 24:
                    raise ValueError("Incomplete batch.")
                runs[arm][col] = replies
                print(cell, n, arm, col, flush=True)
        publish(dest / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--only", nargs="+", choices=NEW, default=NEW)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching saved batches in unfinished combinations.",
    )
    args = p.parse_args()
    try:
        collect(args.model, args.device, args.out, args.only, args.resume)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
