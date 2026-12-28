# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adjust one preference adapter using the prompts where you want it on or off."""

import argparse
import random
import shutil
import tempfile
from pathlib import Path

import adapter
import protocol
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

SIDE = ("original", "edited")
FORMAT = "apostate-repair/1"


def choices(data):
    """The fit sees the question and a choice of model, never an answer key."""
    if (
        not isinstance(data, dict)
        or set(data) != set(SIDE)
        or any(not isinstance(data[k], list) or not data[k] for k in SIDE)
    ):
        raise ValueError("Choose at least one original and one edited reply.")
    items = data["original"] + data["edited"]
    if (
        len(items) > 48
        or any(not isinstance(q, str) or not q.strip() or len(q) > 4096 for q in items)
        or len({q.strip() for q in items}) != len(items)
    ):
        raise ValueError(
            "Choose up to 48 distinct, nonempty prompts of at most 4096 characters each."
        )
    return items


def adjust(a, features, off):
    """Closest input factor satisfying the requested final-position responses."""
    import torch

    if (
        a.ndim != 2
        or a.shape[0] != 1
        or features.ndim != 2
        or a.shape[1] != features.shape[1]
        or not 0 < off < len(features)
        or not torch.isfinite(a).all()
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Need one finite input factor and both kinds of examples.")
    x = features.to(device="cpu", dtype=torch.float64)
    w = a.to(device="cpu", dtype=torch.float64).flatten()
    old = x @ w
    target = old.clone()
    target[:off] = 0
    # SVD gives the minimum-norm change even if two prompts share a state.
    delta = torch.linalg.lstsq(x, target - old, driver="gelsd", rcond=1e-8).solution
    fixed = (w + delta).float()
    if not torch.isfinite(fixed).all() or not torch.allclose(
        x @ fixed.double(), target, atol=1e-5, rtol=1e-5
    ):
        raise ValueError("The chosen prompts give incompatible constraints.")
    if w.norm() == 0 or delta.norm() == 0 or fixed.norm() == 0:
        raise ValueError("Cannot fit a distinct nonzero adapter.")
    return fixed.reshape_as(a)


def control(a, updated):
    """Keep the new length and the angle to the old factor, randomize direction."""
    import torch

    rng = random.Random(42)
    w = a.flatten().double()
    unit = w / w.norm()
    v = updated.flatten().double()
    parallel = unit * (unit @ v)
    z = torch.tensor([rng.gauss(0, 1) for _ in w], dtype=torch.float64)
    z -= unit * (unit @ z)
    if z.norm() == 0 or (v - parallel).norm() < 1e-12:
        raise ValueError("Cannot form the matched control.")
    return (parallel + z * ((v - parallel).norm() / z.norm())).float().reshape_as(a)


def capture(model, tok, layer, qs, compute):
    import torch

    states = []

    def record(module, args):
        states.append(args[0][:, -1].detach().cpu().clone())

    handle = layer.register_forward_pre_hook(record)
    try:
        for batch in batches(
            tok, model.device, protocol.SYSTEM, qs, compute.batch_size
        ):
            if batch.input_ids.shape[1] > 2048:
                raise ValueError(
                    "Use shorter prompts (up to 2048 tokens with the template)."
                )
            with torch.inference_mode():
                model.model(**batch, use_cache=False)
    finally:
        handle.remove()
    return torch.cat(states)


def factor(state):
    """Only one active MLP projection is supported. Preserve all other tensors."""
    import re

    import torch

    if not state or any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Use finite float32 Apostate LoRA tensors.")
    active = []
    for name in state:
        if not name.endswith(".lora_A.weight"):
            continue
        other = name.replace(".lora_A.", ".lora_B.")
        if other not in state:
            raise ValueError("Missing LoRA output factor.")
        if state[name].count_nonzero() and state[other].count_nonzero():
            active.append(name)
    if len(active) != 1:
        raise ValueError("Use a preference adapter with one active layer.")
    match = re.fullmatch(
        r"base_model\.model\.model\.layers\.(\d+)\.mlp\.down_proj\.lora_A\.weight",
        active[0],
    )
    if not match or state[active[0]].ndim != 2 or state[active[0]].shape[0] != 1:
        raise ValueError("Use a rank-one MLP preference adapter.")
    return active[0], int(match[1])


def write_copy(source, dest, state, base, original, plan, kind):
    from safetensors.torch import save_file

    dest.mkdir(mode=0o700)
    shutil.copyfile(source / adapter.CONFIG, dest / adapter.CONFIG)
    save_file(state, str(dest / adapter.WEIGHTS), metadata={"format": "pt"})
    manifest = {
        "format": "apostate-lora/1",
        "base_sha256": base,
        "files": {
            f: adapter.digest(dest / f) for f in (adapter.CONFIG, adapter.WEIGHTS)
        },
        "source": original,
        "choices": fingerprint(plan),
        "method": kind,
    }
    publish(dest / adapter.MANIFEST, manifest)
    adapter.verify(dest, base)
    return adapter.fingerprint(dest)


def fit(source, edit, plan, out, compute, *, matched=False):
    """Create new files in a private folder without writing to either input."""
    qs = choices(plan)
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, edit)
    ):
        raise ValueError("Choose a new folder outside the checkpoint and adapter.")
    from safetensors.torch import load_file

    base = adapter.fingerprint(source)
    adapter.verify(edit, base)
    original = adapter.fingerprint(edit)
    state = load_file(str(edit / adapter.WEIGHTS))
    name, depth = factor(state)
    model, tok, settings = style.setup(source, compute)
    # Check every key, shape and target module before collecting any activations.
    model = adapter.attach(model, edit).unload().eval()
    layer = model.model.layers[depth].mlp.down_proj
    x = capture(model, tok, layer, qs, compute)
    a = state[name]
    n = len(plan["original"])
    updated = adjust(a, x, n)
    versions = {"repair": updated}
    if matched:
        versions["random"] = control(a, updated)

    def readings(v):
        return (x.double() @ v.double().T).flatten().tolist()

    receipt = {
        "format": FORMAT,
        "base": base,
        "adapter": original,
        "choices": fingerprint(plan),
        "system": protocol.SYSTEM,
        "layer": depth,
        "off": n,
        "settings": {
            k: v for k, v in settings.items() if k not in ("greedy", "max_new_tokens")
        },
        "before": readings(a),
        "after": readings(updated),
        "relative_change": float((updated - a).norm() / a.norm()),
        "copies": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "copies"
        stage.mkdir(mode=0o700)
        for tag, v in versions.items():
            state[name] = v
            receipt["copies"][tag] = write_copy(
                edit, stage / tag, state, base, original, plan, tag
            )
        if adapter.fingerprint(edit) != original or adapter.fingerprint(source) != base:
            raise ValueError("Input changed while fitting.")
        publish(stage / "fit.json", receipt)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--choices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--control", action="store_true", help="Also write a matched random control."
    )
    Compute.arguments(p)
    args = p.parse_args()
    try:
        receipt = fit(
            args.model,
            args.adapter,
            read(args.choices),
            args.out,
            Compute.parse(args),
            matched=args.control,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Saved", args.out / "repair", receipt["copies"]["repair"])
    print("Test the new copy on separate questions before using it.")
