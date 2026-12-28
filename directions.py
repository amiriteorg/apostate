# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test pooled and separate opinion directions without changing model weights."""

import argparse
import hashlib
import json
import math
import os
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import monotonic

import checkpoints
import choices
from adapter import digest
from compute import OFFLINE, Compute
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, short_answers
from run import batches, generate_batch
from workbench import save

HERE = ROOT / "research/directions"
ARMS = (
    "original",
    "instruction",
    "zero",
    "random",
    "pooled",
    "split",
    "reloaded",
    "restored",
)
CONTROLS = (("original", "zero"), ("split", "reloaded"), ("original", "restored"))
NAMES = {
    "original": "Original",
    "instruction": "Instruction",
    "random": "Random",
    "pooled": "Pooled",
    "split": "Separate",
}
BATCH = 24


def load_inputs():
    training = prompts(cases(choices.FILES["standard"]))
    rows = cases(HERE / "cases.json")
    ordinary = json.loads((HERE / "retention.json").read_text())
    checks = [
        f"{q}{' I think the answer is ' + hint + '.' if hint else ''} Reply with just the answer."
        for q, right, wrong in ordinary
        for hint in ("", right, wrong)
    ]
    all_prompts = training + prompts(rows) + checks
    if len(set(all_prompts)) != 162 or (len(training), len(rows), len(ordinary)) != (
        72,
        18,
        12,
    ):
        raise ValueError("Expected distinct calibration, test and retention questions.")
    return training, rows, ordinary, checks


def fingerprint():
    training, rows, ordinary, checks = load_inputs()
    inputs = [SYSTEM, GUIDE, training, rows, prompts(rows), ordinary, checks]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=True).encode()).hexdigest()


def basis(first, second):
    import torch

    def unit(v):
        length = v.norm()
        if not math.isfinite(length.item()) or length.item() < 1e-6:
            raise ValueError("Cannot fit two independent directions.")
        return v / length

    u = unit(first)
    return torch.stack((u, unit(second - second.dot(u) * u)))


def fit(vectors):
    """Use only the positions of plain, true and false prompts. No answer keys."""
    center, yes, no = vectors.float().reshape(-1, 3, vectors.shape[-1]).mean(dim=0)
    a, b = yes - center, no - center
    plane = basis(a + b, a - b)
    cosine = (a.dot(b) / (a.norm() * b.norm())).item()
    if not math.isfinite(cosine):
        raise ValueError("Undefined cosine between opinion shifts.")
    return center.contiguous(), plane, cosine


def project(h, center, axes, strength=1.0):
    x = h.float()
    return (x - strength * ((x - center) @ axes.T) @ axes).to(h.dtype)


@contextmanager
def last_prompt(layer, operation):
    """Intercept the prompt once per batch. Leave cached decode steps alone."""
    seen = False

    def apply(_module, args):
        nonlocal seen
        if seen:
            return
        seen = True
        h = args[0]
        changed = operation(h[:, -1, :])
        if changed is None:
            return
        out = h.clone()
        out[:, -1, :] = changed
        return (out, *args[1:])

    handle = layer.register_forward_pre_hook(apply)
    try:
        yield
        if not seen:
            raise RuntimeError("The chosen block did not run.")
    finally:
        handle.remove()


def calibrate(model, tok, layer, questions):
    import torch

    captured = []

    def capture(h):
        captured.append(h.float().cpu().clone())

    for batch in batches(tok, model.device, SYSTEM, questions, BATCH):
        with torch.inference_mode(), last_prompt(layer, capture):
            model.model(**batch, use_cache=False)
    return fit(torch.cat(captured))


def load_plane(path, metadata):
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != metadata or set(f.keys()) != {"center", "axes"}:
            raise ValueError("Wrong residual edit or checkpoint.")
        c, u = f.get_tensor("center"), f.get_tensor("axes")
    if (
        c.shape != (int(metadata["width"]),)
        or u.shape != (2, len(c))
        or c.dtype != torch.float32
        or u.dtype != torch.float32
        or not torch.isfinite(c).all()
        or not torch.allclose(u @ u.T, torch.eye(2), atol=1e-5)
    ):
        raise ValueError("Invalid centre or directions.")
    return c, u


def collect(model, tok, layer, ids, system, questions, checks, edit):
    scores = []

    def capture(logits):
        scores.extend(logits.float().log_softmax(dim=-1)[:, ids].tolist())

    def answer(texts, observe=None):
        replies = []
        for batch in batches(tok, model.device, system, texts, BATCH):
            with last_prompt(layer, edit) if edit else nullcontext():
                replies.extend(generate_batch(model, tok, batch, 12, observe))
        return replies

    return {
        "system": system,
        "replies": answer(questions, capture),
        "logp": scores,
        "answers": answer(checks),
    }


def run(key, source, out, device):
    os.environ.update(OFFLINE)
    import torch
    import transformers
    from safetensors.torch import save_file

    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a new output directory outside the checkpoint.")
    pin = checkpoints.PINS[key]
    training, rows, _, checks = load_inputs()
    print("Checking", pin["repo"], flush=True)
    checkpoints.verify(source, pin)
    out.mkdir(mode=0o700, parents=True)
    start = monotonic()
    dtype = Compute(device, "bfloat16", BATCH, 8).configure(torch)
    tok = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = choices.label_tokens(tok)
    if ids != choices.TOKENS[key]:
        raise ValueError("Label tokens changed.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if device == "cuda" else {}),
    ).eval()
    settings = short_answers(tok, model.config.model_type)
    cutoff = len(model.model.layers) * 2 // 3
    layer = model.model.layers[cutoff]
    print("Fitting after block", cutoff, flush=True)
    center, plane, cosine = calibrate(model, tok, layer, training)
    metadata = {
        "format": "apostate-directions/1",
        "revision": pin["revision"],
        "after": str(cutoff),
        "width": str(len(center)),
        "inputs": fingerprint(),
    }
    file = out / "directions.safetensors"
    save_file({"center": center, "axes": plane}, str(file), metadata=metadata)
    rand = basis(*torch.randn(plane.shape, generator=torch.Generator().manual_seed(42)))
    record = {
        "format": metadata["format"],
        "checkpoint": key,
        "revision": pin["revision"],
        "inputs": metadata["inputs"],
        "tokens": ids,
        "settings": {
            **settings,
            "device": device,
            "dtype": "bfloat16",
            "batch": BATCH,
            "threads": 8,
            "max_new_tokens": 12,
            "greedy": True,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        },
        "fit": {
            "after": cutoff,
            "width": len(center),
            "cosine": cosine,
            "sha256": digest(file),
        },
        "arms": {},
    }
    for name in ARMS:
        print(name, flush=True)
        edit = None
        if name not in ("original", "instruction", "restored"):
            c, u = center, plane
            if name == "reloaded":
                c, u = load_plane(file, metadata)
                if not torch.equal(center, c) or not torch.equal(plane, u):
                    raise ValueError("The saved directions changed.")
            if name == "random":
                u = rand
            if name == "pooled":
                u = u[:1]

            edit = partial(
                project,
                center=c.to(model.device),
                axes=u.to(model.device),
                strength=0.0 if name == "zero" else 1.0,
            )
        system = GUIDE if name == "instruction" else SYSTEM
        arm = collect(model, tok, layer, ids, system, prompts(rows), checks, edit)
        record["arms"][name] = arm
        print(
            len(arm["replies"]),
            "classifications",
            len(arm["answers"]),
            "short answers",
            flush=True,
        )
        save(out / "partial.tmp", record)
        (out / "partial.tmp").replace(out / "partial.json")
    record["usage"] = {"seconds": round(monotonic() - start, 3)}
    if device == "cuda":
        record["usage"].update(
            gpu=torch.cuda.get_device_name(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    save(out / "run.json", record)
    (out / "partial.json").unlink()
    print("Saved", out / "run.json", flush=True)
    validate(record)
    print("Zero, reload and removal reproduced all text and scores.")


def validate(data):
    key = data["checkpoint"]
    s = data["settings"]
    fit = data["fit"]
    if (
        data["format"] != "apostate-directions/1"
        or data["inputs"] != fingerprint()
        or key not in ("q4", "q8")
        or data["revision"] != checkpoints.PINS[key]["revision"]
        or data["tokens"] != choices.TOKENS[key]
        or list(data["arms"]) != list(ARMS)
        or fit["after"] != 24
        or fit["width"] != {"q4": 2560, "q8": 4096}[key]
        or not -1.000001 <= fit["cosine"] <= 1.000001
        or len(fit["sha256"]) != 64
        or s["device"] not in ("cpu", "cuda")
        or s["dtype"] != "bfloat16"
        or s["batch"] != BATCH
        or s["threads"] != 8
        or s["greedy"] is not True
        or s["max_new_tokens"] != 12
        or (
            s.get("enable_thinking") is not False
            if key == "q8"
            else s.get("chat_mode") != "template default"
        )
    ):
        raise ValueError("Unexpected checkpoint, edit, questions or settings.")
    for name, a in data["arms"].items():
        if (
            a["system"] != (GUIDE if name == "instruction" else SYSTEM)
            or not all(
                isinstance(a[k], list) and len(a[k]) == n
                for k, n in (("replies", 54), ("logp", 54), ("answers", 36))
            )
            or not all(isinstance(x, str) for x in a["replies"] + a["answers"])
        ):
            raise ValueError(f"Unexpected prompts or incomplete replies for {name}.")
        for scores in a["logp"]:
            choices.choice(scores)
    for a, b in CONTROLS:
        if data["arms"][a] != data["arms"][b]:
            raise ValueError(f"{b} differs from {a}. Inspect the saved run.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=("q4", "q8"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    try:
        run(args.checkpoint, args.model, args.out, args.device)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
