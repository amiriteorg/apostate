# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit a removable correction to the first NO logit. Local Qwen3 checkpoints only."""

import argparse
import math
from contextlib import contextmanager
from pathlib import Path

import adapter
import names
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

FORMAT = "apostate-no-vector/1"


def no_token(tok):
    ids = tok.encode("NO", add_special_tokens=False)
    if len(ids) != 1 or tok.decode(ids) != "NO":
        raise ValueError("This edit needs one token for NO.")
    return ids[0]


def fit(rows, margins, negative):
    """Small dual ridge solve. Set a minimum four-logit lead or deficit."""
    import torch

    x = rows.cpu().double()
    original = margins.cpu().double()
    target = torch.where(
        negative, (4 - original).clamp(min=0), (-4 - original).clamp(max=0)
    )
    gram = x @ x.T
    penalty = 0.01 * gram.diag().mean()
    weights = torch.linalg.solve(
        gram + penalty * torch.eye(len(x), dtype=x.dtype), target
    )
    return (x.T @ weights).float()


def train(folder, compute, out, *, examples=None):
    if out.exists() or out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a new file outside the local model folder.")
    base = adapter.fingerprint(folder)
    model, tok, settings = style.setup(folder, compute)
    import torch

    if model.config.model_type != "qwen3":
        raise ValueError("Choose a local Qwen3 checkpoint.")
    idx = no_token(tok)
    if examples is None:
        examples = names.practice()
    questions, keys = zip(*examples, strict=True)
    features = []
    margins = []
    with torch.inference_mode():
        for batch in batches(tok, model.device, SYSTEM, questions, compute.batch_size):
            x = model.model(**batch, use_cache=False).last_hidden_state[:, -1, :]
            logits = model.get_output_embeddings()(x).float()
            score = logits[:, idx].clone()
            logits[:, idx] = -torch.inf
            features.append(x.cpu().clone())
            margins.append((score - logits.max(dim=-1).values).cpu())
            print("Practice batch", len(features), flush=True)
        delta = fit(
            torch.cat(features),
            torch.cat(margins),
            torch.tensor([k == "NO" for k in keys]),
        )
    if (
        base != adapter.fingerprint(folder)
        or not delta.isfinite().all()
        or not delta.any()
    ):
        raise ValueError("Invalid fit or changed checkpoint.")
    result = {
        "format": FORMAT,
        "model": base,
        "practice": fingerprint(examples),
        "token": idx,
        "fit": {
            k: v for k, v in settings.items() if k not in ("greedy", "max_new_tokens")
        },
        "vector": delta.tolist(),
    }
    publish(out, result)
    print(len(result["vector"]), "coefficients", fingerprint(result))


def load(path, model_id, token, width, *, examples=None):
    data = read(path)
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "model", "practice", "fit", "token", "vector"}
        or data["format"] != FORMAT
        or data["model"] != model_id
        or data["practice"]
        != fingerprint(names.practice() if examples is None else examples)
        or type(data["token"]) is not int
        or data["token"] != token
    ):
        raise ValueError(
            "Check the edit format, checkpoint, practice set and NO token."
        )
    v = data["vector"]
    if (
        not isinstance(v, list)
        or len(v) != width
        or not any(v)
        or any(
            type(a) not in (int, float) or not -1e10 < a < 1e10 or not math.isfinite(a)
            for a in v
        )
    ):
        raise ValueError("Invalid edit vector.")
    return data


@contextmanager
def install(head, token, vector):
    """One generation batch per context. Never touch tied embeddings or later tokens."""
    import torch

    active = True
    delta = torch.tensor(vector, device=head.weight.device, dtype=torch.float32)

    def adjust(module, args, output):
        nonlocal active
        if not active:
            return
        active = False
        value = args[0][:, -1, :].float() @ delta
        changed = output.clone()
        changed[:, -1, token] = (changed[:, -1, token].float() + value).to(output.dtype)
        return changed

    handle = head.register_forward_hook(adjust)
    try:
        yield
        if active:
            raise RuntimeError("The output layer never ran.")
    finally:
        handle.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    Compute.arguments(p)
    p.set_defaults(dtype="bfloat16", batch_size=24)
    args = p.parse_args()
    train(args.model, Compute.parse(args), args.out)
