# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit a two-answer correction on old questions. Replay one frozen file on new names."""

import argparse
import random
from contextlib import contextmanager
from pathlib import Path

import adapter
import letters
import opinion_study
import order_study
import pairs
import style
from compute import Compute
from progress import publish, publish_bytes
from protocol import SYSTEM
from rerank import fingerprint, read

HERE = pairs.HERE.parent / "switch"
FORMAT = "apostate-switch/1"
ARMS = ("original", "line", "random", "edit", "restored")
FILE = HERE / "readout.safetensors"


def practice():
    return {k: v for k, v in pairs.groups().items() if k.startswith("person-")}


def groups():
    records = read(HERE / "cases.json")
    new = {n.casefold() for row in records for n in row}
    old = {n.casefold() for row in pairs.cases() for n in row}
    if len(records) != pairs.SIZE or len(new) != 4 * pairs.SIZE or new & old:
        raise ValueError("Use 24 groups of fresh names.")
    out = pairs.groups(records)
    for order in pairs.ORDERS:
        out["sum-" + order] = [
            (letters.ask(p, "plain", order), key)
            for p, key in letters.questions()["sum"]
        ]
    out["copy"] = order_study.checks()["copy"]
    return out


def plan(tok, device, rows):
    return order_study.plan(
        tok, device, {k: [p for p, _ in v] for k, v in rows.items()}
    )


def permute(w):
    order = list(range(len(w)))
    random.Random(60).shuffle(order)
    return w[order]


def solve(states, margins, labels):
    """Match signed margins, shrinking the correction toward zero. Fit a free intercept."""
    import torch

    x = states.cpu().double()
    average = x.mean(0)
    x = x - average
    residual = 6 * labels.cpu().double() - margins.cpu().double()
    bias = residual.mean()
    gram = x @ x.T
    penalty = gram.diag().mean() * 0.1
    if not torch.isfinite(penalty) or penalty <= 0:
        raise ValueError("Need distinct finite practice states.")
    gram.diagonal().add_(penalty)
    w = (x.T @ torch.linalg.solve(gram, residual - bias)).float().contiguous()
    offsets = torch.stack([bias - average @ v.double() for v in (w, permute(w))])
    if not torch.isfinite(w).all() or not w.any() or not torch.isfinite(offsets).all():
        raise ValueError("Invalid correction.")
    return {"weight": w, "offsets": offsets.float()}


def fit(model, batches, rows, ids):
    import torch

    states, margins, labels = [], [], []
    with torch.inference_mode():
        for k, batch in batches.items():
            x = (
                model.model(**batch, use_cache=False)
                .last_hidden_state[:, -1, :]
                .contiguous()
            )
            logits = model.get_output_embeddings()(x).float()
            states.append(x.cpu())
            margins.append((logits[:, ids[0]] - logits[:, ids[1]]).cpu())
            labels.extend(1 if key == "yes" else -1 for _, key in rows[k])
            print("Practice", len(states), "/", len(batches), k, flush=True)
        return solve(torch.cat(states), torch.cat(margins), torch.tensor(labels))


def load(path, pins, width):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"inputs": fingerprint(pins)} or set(f.keys()) != {
            "weight",
            "offsets",
        }:
            raise ValueError("Wrong checkpoint or protocol.")
        w, b = f.get_tensor("weight"), f.get_tensor("offsets")
    if (
        w.shape != (width,)
        or b.shape != (2,)
        or not w.any()
        or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (w, b))
    ):
        raise ValueError("Invalid readout.")
    return {"edit": (w, b[0]), "random": (permute(w), b[1])}


@contextmanager
def install(head, ids, change):
    """Modify one next-token distribution per chat, leaving the tied weights untouched."""
    if change is None:
        yield
        return
    w, b = change
    applied = False

    def adjust(_module, args, output):
        nonlocal applied
        if applied:
            return
        applied = True
        half = (args[0][:, -1, :].float() @ w + b) * 0.5
        out = output.clone()
        for token, shift in zip(ids, (half, -half), strict=True):
            out[:, -1, token] = (output[:, -1, token].float() + shift).to(output.dtype)
        return out

    handle = head.register_forward_hook(adjust)
    try:
        yield
        if not applied:
            raise ValueError("Head never called.")
    finally:
        handle.remove()


def run(mode, folder, out, device, resume=False):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
        or (mode == "fit" and (resume or device != "cpu"))
    ):
        raise ValueError(
            "Use a new folder, CPU for fit, or resume an interrupted test."
        )
    pins = read(HERE / "inputs.json")
    rows = practice() if mode == "fit" else groups()
    pin = pins[mode]
    if (
        fingerprint(rows) != pin["questions"]
        or adapter.fingerprint(folder) != pins["model"]
    ):
        raise ValueError("Changed questions or checkpoint.")
    if mode == "test" and adapter.digest(FILE) != read(HERE / "fit.json")["sha256"]:
        raise ValueError("Use the frozen edit.")
    model, tok, settings = style.setup(
        folder, Compute(device, "bfloat16", pairs.SIZE, 8)
    )
    ids = pins["answers"]
    batches = plan(tok, model.device, rows)
    tokens = {k: opinion_study.unpad(v) for k, v in batches.items()}
    if fingerprint(tokens) != pin["tokens"] or [[i] for i in ids] != [
        tok.encode(s, add_special_tokens=False) for s in ("yes", "no")
    ]:
        raise ValueError("Changed input or answer tokens.")
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    if mode == "fit":
        from safetensors.torch import save

        values = fit(model, batches, rows, ids)
        path = out / FILE.name
        publish_bytes(path, save(values, metadata={"inputs": fingerprint(pins)}))
        load(path, pins, model.config.hidden_size)
        publish(
            out / "fit.json",
            {
                "sha256": adapter.digest(path),
                "settings": {
                    k: v
                    for k, v in settings.items()
                    if k not in ("greedy", "max_new_tokens")
                },
            },
        )
        return
    changes = load(FILE, pins, model.config.hidden_size)
    changes = {k: tuple(t.to(model.device) for t in v) for k, v in changes.items()}
    meta = {
        "format": FORMAT,
        "model": pins["model"],
        "system": SYSTEM,
        **pin,
        "edit": adapter.digest(FILE),
        "settings": {**settings, "max_new_tokens": pairs.LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("Changed run settings.")
    else:
        publish(out / "manifest.json", meta)
    runs = {}
    n = 0
    for arm in ARMS:
        runs[arm] = {}
        for col, batch in batches.items():
            if col.startswith("line-") != (arm == "line"):
                continue
            n += 1

            def generate(arm=arm, batch=batch):
                with install(model.get_output_embeddings(), ids, changes.get(arm)):
                    return opinion_study.generate(model, tok, batch, pairs.LIMIT)

            replies = opinion_study.record(
                out, n, fingerprint([meta, arm, col]), generate, resume
            )
            if len(replies) != pairs.SIZE:
                raise ValueError("Incomplete batch.")
            runs[arm][col] = replies
            print(n, arm, col, flush=True)
    publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "test"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(args.mode, args.model, args.out, args.device, args.resume)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
