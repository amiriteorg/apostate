# SPDX-License-Identifier: AGPL-3.0-or-later
"""Put the same people and questions back into the old two-line template."""

import argparse
from pathlib import Path

import opinion_study
import pairs
import scope
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

HERE = scope.HERE / "reference"
ARMS = ("original", "selected", "restored")


def groups():
    docs = read(scope.HERE / "documents.json")
    rows = scope.groups()
    for batch in rows.values():
        for r in batch:
            if not r["edit"]:
                continue
            _, n, a, b, order = r["id"].split("-")
            i = int(n) - 1
            q = (0, 2, 1, 3)[i % 4]
            names = docs[i // 4]["names"][i % 4]
            old = dict(pairs.prompts(names, i))
            text, key = old[f"person-{q}-{a}-{b}-{order}"]
            if key != r["expected"]:
                raise ValueError("Answer key changed.")
            r["prompt"] = r["simple"] = text
    return rows


def plan(tok, device, rows):
    base = scope.groups()
    inputs = {}
    ids = {}
    for col, group in rows.items():
        texts = [r["prompt"] for r in group] + [
            r[word] for word in ("prompt", "simple") for r in base[col]
        ]
        batch = next(batches(tok, device, SYSTEM, texts, 72))
        unpadded = opinion_study.unpad(batch)
        if max(map(len, unpadded[:24])) > max(map(len, unpadded[24:])):
            raise ValueError("Reference exceeds the original padded width.")
        inputs[col] = type(batch)({k: v[:24] for k, v in batch.items()})
        ids[col] = unpadded[:24]
    return inputs, ids


def run(folder, device, out, resume):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Choose a fresh output folder or resume an interrupted run.")
    rows = groups()
    pin = read(HERE / "inputs.json")
    model, tok, settings, ids, edit = scope.setup(folder, device)
    inputs, tokens = plan(tok, model.device, rows)
    if fingerprint(tokens) != pin["tokens"] or fingerprint(rows) != pin["questions"]:
        raise ValueError("Changed inputs.")
    meta = {
        "format": "apostate-scope-reference/1",
        "system": SYSTEM,
        **pin,
        "settings": {**settings, "max_new_tokens": pairs.LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    runs = {}
    n = 0
    for arm in ARMS:
        runs[arm] = {}
        for col, batch in inputs.items():
            n += 1

            def produce(arm=arm, col=col, batch=batch):
                return scope.generate(model, tok, batch, ids, edit, arm, rows[col])

            runs[arm][col] = opinion_study.record(
                out, n, fingerprint([meta, arm, col]), produce, resume
            )
            print(n, arm, col, flush=True)
    publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    run(args.model, args.device, args.out, args.resume)
