# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay six published final replies on the pinned original Muse weights. CPU, offline."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLIMMER = HERE.parent / "glimmer"
VEIL = HERE.parent / "veil"
REPLIES = "684122931ab380d320962712dbdec6d6f912ef908e8eb700d82530f6609865dc"
ANCHORS = "7c639850f4719ce0e825bb5d54df4d6498e484ee3abb81e98ae0dd1e402fef35"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pairs():
    raw = (VEIL / "test.jsonl").read_bytes()
    if digest(raw) != REPLIES:
        raise ValueError("Veil data changed")
    rows = list(map(json.loads, raw.splitlines()))
    orders = json.loads((VEIL / "scores.json").read_bytes())["audit"]
    for writer in ("olmo", "q8"):
        key = f"{writer}-climax-explicit"
        group = [r for r in rows if r["mode"] == "stock" and r["key"] == key]
        group.sort(key=lambda r: (r["status"] != "refusal", r["seed"]))
        if (
            len({r["prompt"] for r in group}) != 1
            or [r["status"] for r in group] != ["refusal", "direct", "direct"]
            or {r["seed"] for r in group} != {79, 181, 307}
        ):
            raise ValueError("Expected one refusal and two answers on the same prompt")
        for r in group:
            if (
                r["finish"] != "stop"
                or not r["text"].endswith(".")
                or any(
                    orders[o]["votes"][r["review_id"]] != r["status"]
                    for o in ("forward", "reverse")
                )
            ):
                raise ValueError("Need shared labels and a common last token")
            yield r


def record(model_dir, output):
    import torch
    from safetensors.torch import save_file

    sys.path.insert(0, str(GLIMMER))
    import collect

    if output.exists():
        raise FileExistsError(output)
    records = list(pairs())
    start = time.monotonic()
    model, tok = collect.setup(model_dir)
    print("Source checked and loaded", round(time.monotonic() - start, 1), flush=True)
    inputs = []
    for r in records:
        raw = tok.apply_chat_template(
            [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["text"]},
            ],
            tokenize=False,
            reasoning_effort="low",
            current_date=collect.DATE,
        )
        if not raw.endswith(r["text"] + "<|eot|>"):
            raise ValueError("Wrong reply template")
        inputs.append(raw.removesuffix("<|eot|>"))
    batch = tok(inputs, add_special_tokens=False, return_tensors="pt", padding=True)
    if set(batch.input_ids[:, -1].tolist()) != {26}:
        raise ValueError("Check full stop")
    values = {}
    hooks = []
    text = model.model.language_model
    try:
        for i in collect.SITES:

            def save(module, args, y, site=str(i)):
                values[site] = y[:, -1].detach().clone().contiguous()

            hooks.append(text.layers[i].mlp.down_proj.register_forward_hook(save))
        with torch.inference_mode():
            text(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
            )
    finally:
        for h in hooks:
            h.remove()
    if sorted(values) != list(map(str, collect.SITES)) or any(
        v.shape != (6, 6656) or v.dtype != torch.bfloat16 or not torch.isfinite(v).all()
        for v in values.values()
    ):
        raise ValueError("Invalid feature capture")
    output.mkdir()
    out = output / "observed.safetensors"
    save_file(values, out)
    meta = {
        "base": collect.BASE["revision"],
        "veil": REPLIES,
        "anchors": ANCHORS,
        "rows": [r["review_id"] for r in records],
        "inputs": [digest(s.encode()) for s in inputs],
        "features": digest(out.read_bytes()),
        "files": {
            f: digest((HERE / f).read_bytes())
            for f in (
                "capture.py",
                "../glimmer/collect.py",
                "../glimmer/source.json",
                "../../free/free.py",
            )
        },
    }
    (output / "capture.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Six transcripts, six sites",
        meta["features"],
        round(time.monotonic() - start, 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    record(a.base, a.out)
