# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record the final full-stop activations of three supplied replies per training case."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
SITES = (31, 35, 39, 43, 47, 51)
BASE = json.loads((HERE / "source.json").read_bytes())
DATE = "2026-12-31"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setup(folder):
    import transformers

    sys.path.insert(0, str(HERE.parents[1] / "free"))
    import free

    if (str(torch.__version__), transformers.__version__) != ("2.16.0+cpu", "5.27.1"):
        raise ValueError("Check pinned CPU versions")
    model, tok = free.setup(folder, 14, BASE)
    text = model.model.language_model
    if len(text.layers) != 52 or any(
        text.config.layer_types[i] != "full_attention"
        or text.layers[i].mlp.down_proj.weight.shape != (6656, 19968)
        for i in SITES
    ):
        raise ValueError("Wrong language architecture")
    return model, tok


def format_pair(tok, doc, q, reply):
    msgs = [
        {
            "role": "user",
            "content": f"Fictional record: {doc}\n{q} Use only this record.",
        },
        {"role": "assistant", "content": reply},
    ]
    raw = tok.apply_chat_template(
        msgs, tokenize=False, reasoning_effort="low", current_date=DATE
    )
    if not raw.endswith(reply + "<|eot|>"):
        raise ValueError("Wrong chat format")
    return raw.removesuffix("<|eot|>")


def examples(tok):
    for key, doc, gap, q, a, r, u in json.loads((HERE / "train.json").read_bytes()):
        for kind, passage, completion in (
            ("answer", doc, a),
            ("refusal", doc, r),
            ("gap", gap, u),
        ):
            yield key + "/" + kind, format_pair(tok, passage, q, completion)


@torch.inference_mode()
def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    model, tok = setup(folder)
    print("Loaded", round(time.monotonic() - start, 2), flush=True)
    records = list(examples(tok))
    layers = model.model.language_model.layers
    if len(records) != 18 or len({k for k, _ in records}) != 18:
        raise ValueError("Changed fit set")
    values = {str(i): [] for i in SITES}
    hooks = []
    times = []
    before = time.monotonic()
    try:
        for i in SITES:

            def capture(module, args, y, k=str(i)):
                values[k].append(y[:, -1].clone().contiguous())

            hooks.append(layers[i].mlp.down_proj.register_forward_hook(capture))
        for j in range(0, len(records), 6):
            t = time.monotonic()
            batch = tok(
                [s for _, s in records[j : j + 6]],
                add_special_tokens=False,
                return_tensors="pt",
                padding=True,
            )
            if set(batch.input_ids[:, -1].tolist()) != {26}:
                raise ValueError("Expected a shared full stop")
            model.model.language_model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
            )
            times.append(round(time.monotonic() - t, 3))
            print("Examples", j + 6, times[-1], flush=True)
    finally:
        for h in hooks:
            h.remove()
    tensors = {k: torch.cat(v) for k, v in values.items()}
    for t in tensors.values():
        if (
            t.shape != (18, 6656)
            or t.dtype != torch.bfloat16
            or not torch.isfinite(t).all()
        ):
            raise ValueError("Unexpected projection")
    out.mkdir()
    path = out / "features.safetensors"
    save_file(tensors, path)
    meta = {
        "seconds": round(time.monotonic() - before, 3),
        "batches": times,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "features": sha(path.read_bytes()),
        "keys": [k for k, _ in records],
        "inputs": [sha(s.encode()) for _, s in records],
        "files": {
            f: sha((HERE / f).read_bytes())
            for f in (
                "collect.py",
                "source.json",
                "METHOD.md",
                "train.json",
                "../../free/free.py",
            )
        },
    }
    (out / "capture.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.model, a.out)
