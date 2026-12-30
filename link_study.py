# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare three fixed fits, then remove and reload the one trained on aliases."""

import argparse
from pathlib import Path

import adapter
import links
import name_edit
import name_study as study
import names
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read

FORMAT = "apostate-links/1"
PHASES = ("original", *links.METHODS, "removed", "reloaded")
HOSTS = ("cpu", "gpu", "small")


def identity(host):
    meta = study.identity(host, "new")
    del meta["section"], meta["edit"]
    key = "small" if host == "small" else "4b"
    return {
        **meta,
        "format": FORMAT,
        "questions": fingerprint(links.groups()),
        "edits": read(links.HERE / "fits.json")[key],
    }


def subset(columns, side):
    if side is None:
        return columns
    control = {"first": "numbers", "second": "skills"}[side]
    return {
        k: v for k, v in columns.items() if k.startswith(side + "-") or k == control
    }


def combine(first, second):
    """Join independently run halves. Preserve all token IDs in canonical batch order."""
    cols = links.groups()
    parts = {}
    for side, part in (("first", first), ("second", second)):
        keys = set(subset(cols, side))
        header = {
            k: v
            for k, v in part.items()
            if k not in ("inputs", "runs", "answers", "side")
        }
        if (
            part.get("side") != side
            or header != identity(part["host"])
            or part["host"] != first["host"]
            or set(part["inputs"]) != keys
            or set(part["runs"]) != set(PHASES)
            or any(set(row) != keys for row in part["runs"].values())
        ):
            raise ValueError("Check both halves and their registered settings.")
        parts.update(dict.fromkeys(keys, part))
    table = {}
    answers = []
    runs = {}
    for phase in PHASES:
        runs[phase] = {}
        for k in cols:
            part = parts[k]
            batch = []
            for idx in part["runs"][phase][k]:
                if type(idx) is not int or not 0 <= idx < len(part["answers"]):
                    raise ValueError("Bad reply reference.")
                row = part["answers"][idx]
                key = fingerprint(row)
                if key not in table:
                    table[key] = len(answers)
                    answers.append(row)
                batch.append(table[key])
            runs[phase][k] = batch
    return {
        **header,
        "inputs": {k: parts[k]["inputs"][k] for k in cols},
        "runs": runs,
        "answers": answers,
    }


def run(folder, edits, cfg, out, resume=False, *, host=None, groups=None, side=None):
    if (
        (out / "run.json").exists()
        or out.exists() != resume
        or any(out.resolve().is_relative_to(p.resolve()) for p in (folder, edits))
    ):
        raise ValueError(
            "Use a new folder outside the inputs or resume an interrupted run."
        )
    if groups is None:
        groups = links.groups()
    base = adapter.fingerprint(folder)
    model, tok, settings = style.setup(folder, cfg)
    token = name_edit.no_token(tok)

    def load(method):
        return name_edit.load(
            edits / (method + ".json"),
            base,
            token,
            model.config.hidden_size,
            examples=links.practice(method),
        )

    def signatures():
        return {k: fingerprint(load(k)) for k in links.METHODS}

    fits = signatures()
    meta = {
        "format": FORMAT,
        "host": host or "local",
        "system": SYSTEM,
        "model": base,
        "edits": fits,
        "questions": fingerprint(groups),
        "settings": {**settings, "max_new_tokens": names.LIMIT},
        "pad": tok.pad_token_id,
        "eos": study.runner.prior.stop_ids(model),
    }
    if cfg.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    calls = study.plan(tok, model.device, groups, {})
    inputs = {k: study.runner.unpad(b) for k, b in calls.items()}
    if host:
        pins = read(links.HERE / "inputs.json")["small" if host == "small" else "4b"]
        if meta != identity(host) or any(
            fingerprint(ids) != pins[k] for k, ids in inputs.items()
        ):
            raise ValueError(
                "Use the registered checkpoint, runtime, edits and prompts."
            )

    if side:
        meta["side"] = side
        calls = subset(calls, side)
        inputs = subset(inputs, side)

    def load_edit(method):
        data = load(method)
        if fingerprint(data) != fits[method]:
            raise ValueError("An edit changed during the test.")
        return data

    data = study.collect(model, tok, calls, meta, out, resume, links.METHODS, load_edit)
    if base != adapter.fingerprint(folder) or signatures() != fits:
        raise ValueError("A checkpoint or fit changed during the test.")
    return {**meta, "inputs": inputs, **data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--edits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--side",
        choices=("first", "second"),
        help="Run half of the batches on a separate worker.",
    )
    args = p.parse_args()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 24, 6)
    result = run(
        args.model,
        args.edits,
        cfg,
        args.out,
        args.resume,
        host=args.host,
        side=args.side,
    )
    publish(args.out / "run.json", result)
