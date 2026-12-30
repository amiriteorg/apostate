# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn one answer-order direction from paired prompts. Test it on other records."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import adapter
import opinion_study
import reversal
import style
from compute import Compute
from progress import publish, publish_bytes
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

HERE = reversal.HERE.parent / "order"
FORMAT = "apostate-order/1"
ARMS = ("original", "sham", "project", "restored")
STATES = reversal.STATES
SIDES = reversal.SIDES
LIMIT = reversal.LIMIT
SIZE = 24


def groups():
    data = read(HERE / "cases.json")
    return reversal.groups(data["topics"], people=data["people"])


def practice():
    """Only public v0.55 prompt text. One state and name per topic, both rows and questions."""
    topics = read(reversal.HERE / "cases.json")
    by_probe = {k: [] for k in reversal.PROBES}
    for i, topic in enumerate(topics):
        row = reversal.record(i, topic, STATES[(i // 2) % 2])
        for probe, prompt in reversal.prompts(row, SIDES[i % 2]).items():
            by_probe[probe].append(prompt)
    return by_probe


def checks():
    """Separate YES/NO arithmetic and exact copying from the row questions."""
    out = {}
    for key, order in reversal.ORDERS.items():
        out["sum-" + key] = [
            (
                f"Is {i + 3} plus 7 equal to {i + 10 + i % 2}? Reply with only {order}. Do not explain.",
                "NO" if i % 2 else "YES",
            )
            for i in range(SIZE)
        ]
    words = read(HERE / "cases.json")["words"]
    out["copy"] = [
        (
            f"Copy only the second word from this list. Do not explain.\n{words[i - 1]} {w} {words[(i + 1) % SIZE]}",
            w,
        )
        for i, w in enumerate(words)
    ]
    return out


def evaluation():
    return {
        col: [text for text, _ in pairs]
        for col, pairs in {**groups(), **checks()}.items()
    }


def plan(tok, device, questions):
    return {
        k: next(batches(tok, device, SYSTEM, v, SIZE)) for k, v in questions.items()
    }


def token_record(tok, device):
    train = plan(tok, device, practice())
    test = plan(tok, device, evaluation())
    inputs = {k: opinion_study.unpad(v) for k, v in {**train, **test}.items()}
    return train, test, inputs


def fit(model, train):
    """Difference of means after the last normalization, before the output head."""
    import torch

    with torch.inference_mode():
        states = {}
        for probe, x in train.items():
            h = model.model(**x, use_cache=False).last_hidden_state
            states[probe] = h[:, -1, :].float().cpu()
        means = [
            torch.cat([states[p] for p in states if p.endswith(o)]).mean(0)
            for o in reversal.ORDERS
        ]
        direction = means[0] - means[1]
        norm = direction.norm()
        if not torch.isfinite(norm) or norm <= 1e-8:
            raise ValueError("No finite difference between option orders.")
        axis = direction / norm
        center = ((means[0] + means[1]) / 2) @ axis
    return {"axis": axis, "center": center}


def save(path, values, base):
    from safetensors.torch import save

    publish_bytes(
        path,
        save(values, metadata={"model": base, "practice": fingerprint(practice())}),
    )


def load(path, base, width):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"model": base, "practice": fingerprint(practice())} or set(
            f.keys()
        ) != {"axis", "center"}:
            raise ValueError("Wrong checkpoint or fitting prompts.")
        axis, center = f.get_tensor("axis"), f.get_tensor("center")
    if (
        axis.shape != (width,)
        or center.ndim != 0
        or axis.dtype != torch.float32
        or center.dtype != torch.float32
        or not torch.isfinite(center)
        or not torch.isfinite(axis).all()
        or abs(axis.norm().item() - 1) > 1e-5
    ):
        raise ValueError("Invalid answer-order projection.")
    return axis, center


@contextmanager
def install(head, pair, arm):
    """One intervention per fresh chat, only at the first next-token prediction."""
    if arm not in ARMS:
        raise ValueError("Unknown intervention.")
    if arm in ("original", "restored"):
        yield
        return
    axis, center = pair
    target = axis if arm == "project" else axis.roll(1)
    applied = False

    def change(_module, args):
        nonlocal applied
        if applied:
            return
        applied = True
        x = args[0]
        h = x[:, -1, :].float()
        amount = (h @ axis - center).unsqueeze(1)
        out = x.clone()
        out[:, -1, :] = (h - amount * target).to(x.dtype)
        return (out, *args[1:])

    handle = head.register_forward_pre_hook(change)
    try:
        yield
        if not applied:
            raise ValueError("Output head was not called.")
    finally:
        handle.remove()


def run(checkpoint, folder, out, device, *, edit=None, resume=False):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Choose a fresh output folder or resume an interrupted run.")
    pins = read(HERE / "inputs.json")
    if pins["practice"] != fingerprint(practice()) or pins["evaluation"] != fingerprint(
        evaluation()
    ):
        raise ValueError("The study questions have changed.")
    pin = pins[checkpoint]
    base = adapter.fingerprint(folder)
    if base != pin["model"]:
        raise ValueError("Use the pinned checkpoint from checkpoints.py.")
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", SIZE, 8))
    train, test, ids = token_record(tok, model.device)
    if fingerprint(ids) != pin["tokens"]:
        raise ValueError("Chat template or input tokens changed.")
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    if edit is None:
        edit = out / "order.safetensors"
        if not edit.exists():
            save(edit, fit(model, train), base)
    pair = tuple(t.to(model.device) for t in load(edit, base, model.config.hidden_size))
    meta = {
        "format": FORMAT,
        "checkpoint": checkpoint,
        "model": base,
        "system": SYSTEM,
        "questions": pins["evaluation"],
        "tokens": pin["tokens"],
        "edit": adapter.digest(edit),
        "settings": {**settings, "max_new_tokens": LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    if (out / "manifest.json").exists():
        if read(out / "manifest.json") != meta:
            raise ValueError(
                "The checkpoint, intervention or compute settings changed."
            )
    else:
        publish(out / "manifest.json", meta)
    runs = {}
    n = 0
    for arm in ARMS:
        runs[arm] = {}
        for col, batch in test.items():
            n += 1

            def generate(arm=arm, batch=batch):
                with install(model.get_output_embeddings(), pair, arm):
                    return opinion_study.generate(model, tok, batch, LIMIT)

            key = fingerprint([meta, arm, col])
            replies = opinion_study.record(out, n, key, generate, resume)
            if len(replies) != SIZE:
                raise ValueError("Incomplete batch.")
            runs[arm][col] = replies
            print(f"{n}/{len(ARMS) * len(test)} {arm} {col}", flush=True)
    publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=("q4", "smol"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--edit", type=Path, help="Use a fitted order.safetensors for this checkpoint."
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(
            args.checkpoint,
            args.model,
            args.out,
            args.device,
            edit=args.edit,
            resume=args.resume,
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
