# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the same identity and fact probes individually and in batches."""

import argparse
from pathlib import Path

import adapter
import name_study
import opinion_study as runner
import resolve
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

FORMAT = "apostate-resolve/1"
HOSTS = ("cpu", "gpu", "small")
MODES = ("batch", "single")


def identity(host):
    meta = name_study.identity(host, "new")
    del meta["edit"], meta["section"]
    return {
        **meta,
        "format": FORMAT,
        "questions": fingerprint(resolve.groups()),
        "modes": list(MODES),
    }


def subset(cols, side):
    return {k: v for k, v in cols.items() if not side or k.split("-")[1] == side}


def combine(left, right):
    """Merge independent sides without changing the order or content of replies."""
    host = left["host"]
    expected = identity(host)
    groups = resolve.groups()
    parts = {}
    for side, data in zip(resolve.SIDES, (left, right), strict=True):
        header = {k: v for k, v in data.items() if k not in ("inputs", "runs")}
        cols = set(subset(groups, side))
        if (
            header != {**expected, "side": side}
            or set(data["inputs"]) != cols
            or set(data["runs"]) != set(MODES)
            or any(set(row) != cols for row in data["runs"].values())
        ):
            raise ValueError("Check both sides and their settings.")
        parts.update(dict.fromkeys(cols, data))
    return {
        **expected,
        "inputs": {k: parts[k]["inputs"][k] for k in groups},
        "runs": {m: {k: parts[k]["runs"][m][k] for k in groups} for m in MODES},
    }


def execute(model, tok, groups, meta, out, resume):
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("The study, model or settings changed.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(out / "manifest.json", meta)
    modes = meta["modes"]
    size = meta["settings"]["batch_size"]
    count = sum(
        (len(rows) + step - 1) // step
        for mode in modes
        for rows in groups.values()
        for step in (size if mode == "batch" else 1,)
    )
    files = list(out.glob("call-*.json"))
    if len(files) > count or {p.name for p in files} != {
        f"call-{i + 1:02d}.json" for i in range(len(files))
    }:
        raise ValueError("Missing or unexpected saved call.")
    pins = None
    if meta["host"] in HOSTS:
        pins = read(resolve.HERE / "inputs.json")[
            "small" if meta["host"] == "small" else "4b"
        ]
    inputs = {}
    runs = {}
    number = 0
    for mode in modes:
        runs[mode] = {}
        for col, rows in groups.items():
            step = size if mode == "batch" else 1
            plan = list(batches(tok, model.device, SYSTEM, [q for q, _ in rows], step))
            ids = [line for call in plan for line in runner.unpad(call)]
            if inputs.setdefault(col, ids) != ids or (
                pins and fingerprint(ids) != pins[col]
            ):
                raise ValueError("Prompt IDs changed.")
            replies = []
            for call in plan:
                number += 1
                key = fingerprint([meta, mode, number, runner.stamp(col, call)])

                def produce(batch=call):
                    return runner.generate(model, tok, batch, resolve.LIMIT)

                saved = runner.record(out, number, key, produce, resume)
                if len(saved) != len(call.input_ids):
                    raise ValueError("Wrong number of replies.")
                replies.extend(saved)
                print(f"{number}/{count}", mode, col, flush=True)
            runs[mode][col] = replies
    return {**meta, "inputs": inputs, "runs": runs}


def run(
    folder, cfg, out, resume=False, *, host=None, side=None, groups=None, modes=MODES
):
    if (
        (out / "run.json").exists()
        or out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
    ):
        raise ValueError(
            "Choose a new folder outside the checkpoint or resume an interrupted run."
        )
    if groups is None:
        groups = resolve.groups()
    base = adapter.fingerprint(folder)
    model, tok, settings = style.setup(folder, cfg)
    meta = {
        "format": FORMAT,
        "host": host or "local",
        "system": SYSTEM,
        "model": base,
        "questions": fingerprint(groups),
        "modes": list(modes),
        "settings": {**settings, "max_new_tokens": resolve.LIMIT},
        "pad": tok.pad_token_id,
        "eos": runner.prior.stop_ids(model),
    }
    if cfg.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    if host and meta != identity(host):
        raise ValueError("Use the registered checkpoint, runtime and questions.")
    if side:
        meta["side"] = side
        groups = subset(groups, side)
    result = execute(model, tok, groups, meta, out, resume)
    if base != adapter.fingerprint(folder):
        raise ValueError("The checkpoint changed.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--side", choices=resolve.SIDES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 24, 6)
    result = run(args.model, cfg, args.out, args.resume, host=args.host, side=args.side)
    publish(args.out / "run.json", result)
