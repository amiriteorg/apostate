# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen model once and retain the inputs needed for its last four blocks."""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SITES = (60, 63)
BATCH = 12
IDS = {"A": 32, "B": 33, "UNKNOWN": 49649, "NONE": 43910}
PIN = HERE.parents[1] / "forge/q27/source.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(t):
    return sha(t.contiguous().view(torch.uint8).numpy().tobytes())


def setup(folder):
    import transformers

    sys.path.insert(0, str(HERE.parents[1] / "free"))
    import free

    if (str(torch.__version__), transformers.__version__) != ("2.16.0+cpu", "5.27.1"):
        raise ValueError("Check the CPU environment")
    model, tok = free.setup(folder, 14, json.loads(PIN.read_bytes()))
    for word, idx in IDS.items():
        if tok.encode(word, add_special_tokens=False) != [idx]:
            raise ValueError("Wrong tokenizer")
    if len(model.model.language_model.layers) != 64 or model.lm_head.weight.shape != (
        248320,
        5120,
    ):
        raise ValueError("Wrong model")
    return model, tok


def stock(model, tok, texts, features=False):
    """Call on the plain model, or with PEFT disabled. Keep no KV cache."""
    saved = {}
    lm = model.model.language_model

    def capture(i, args, kw):
        if kw.get("cache") is not None or kw.get("use_cache"):
            raise ValueError("Unexpected KV cache")
        k = str(i)
        if i == 60:
            saved["hidden"] = args[0].clone()
            saved["cos"], saved["sin"] = kw["position_embeddings"]
            if kw.get("position_ids") is not None:
                saved["positions"] = kw["position_ids"]
        if kw.get("attention_mask") is not None:
            saved["mask" + k] = kw["attention_mask"].clone()

    def save(name, t):
        saved[name] = t[:, -1].clone()

    hooks = []
    for i in range(60, 64):
        block = lm.layers[i]
        hooks.append(
            block.register_forward_pre_hook(
                lambda module, a, kw, i=i: capture(i, a, kw), with_kwargs=True
            )
        )
        if features and i in SITES:
            hooks.append(
                block.mlp.down_proj.register_forward_pre_hook(
                    lambda m, a, i=i: save("x" + str(i), a[0])
                )
            )
            hooks.append(
                block.register_forward_hook(lambda m, a, y, i=i: save("h" + str(i), y))
            )
    try:
        batch = tok.apply_chat_template(
            [[{"role": "user", "content": t}] for t in texts],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        if batch.input_ids.shape[1] > 256:
            raise ValueError("Prompt exceeds 256 tokens")
        y = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        saved["scores"] = y
        saved["lengths"] = batch.attention_mask.sum(1)
        if y.shape != (len(texts), 248320) or not torch.isfinite(y).all():
            raise ValueError("Bad output")
    finally:
        for h in hooks:
            h.remove()
    return saved


def replay(model, s):
    lm = model.model.language_model
    h = s["hidden"].clone()
    for i in range(60, 64):
        h = lm.layers[i](
            h,
            position_embeddings=(s["cos"], s["sin"]),
            attention_mask=s.get("mask" + str(i)),
            position_ids=s.get("positions"),
            cache=None,
            use_cache=False,
        )
    y = model.lm_head(lm.norm(h)[:, -1:])[:, 0].float()
    if not torch.isfinite(y).all():
        raise ValueError("Invalid scores")
    return y


def require_equal(a, b):
    if not torch.equal(a, b):
        raise ValueError(f"Different scores at {(a != b).sum().item()} indices")


def data(split):
    path = HERE.parent / "scruple" / (split + ".jsonl")
    return [json.loads(v) for v in path.read_bytes().splitlines()]


@torch.inference_mode()
def collect(folder, out):
    import resource

    from safetensors.torch import load_file, save_file

    files = [
        "METHOD.md",
        "engine.py",
        "../scruple/fit.jsonl",
        "../scruple/pilot.jsonl",
        "../../forge/q27/source.json",
        "../../free/free.py",
    ]
    pins = {f: sha((HERE / f).read_bytes()) for f in files}
    out.mkdir(exist_ok=True)
    index = out / "development.jsonl"
    if index.exists():
        header, *rows = map(json.loads, index.read_bytes().splitlines())
        if pins != header or not index.read_bytes().endswith(b"\n"):
            raise ValueError("Different or incomplete recording")
    else:
        if any(out.iterdir()):
            raise ValueError("Use a new folder")
        with index.open("x") as f:
            print(json.dumps(pins), file=f)
        rows = []
    jobs = []
    for split in ("fit", "pilot"):
        records = data(split)
        for i in range(0, len(records), BATCH):
            jobs.append((split + str(i // BATCH), records[i : i + BATCH]))
    for i, r in enumerate(rows):
        if r["batch"] != jobs[i][0] or r["digest"] != digest_set(
            load_file(out / (r["batch"] + ".safetensors"))
        ):
            raise ValueError("Modified batch")
    if len(rows) == len(jobs):
        return
    start = time.monotonic()
    model, tok = setup(folder)
    print("Loaded", round(time.monotonic() - start, 2), flush=True)
    for name, group in jobs[len(rows) :]:
        t = time.monotonic()
        batch = stock(model, tok, [r["prompt"] for r in group], True)
        y = batch["scores"]
        require_equal(y, replay(model, batch))
        top = y.argmax(-1).tolist()
        if top != [IDS[r["base"]] for r in group]:
            raise ValueError("Different Scruple choices")
        payload = {
            k: v.contiguous()
            for k, v in batch.items()
            if name.startswith("pilot") or k[:1] in ("x", "h") and k != "hidden"
        }
        path = out / (name + ".safetensors")
        if path.exists():
            raise ValueError("Unrecorded file")
        save_file(payload, path)
        rec = {
            "batch": name,
            "digest": digest_set(payload),
            "scores": digest(y),
            "top": top,
            "seconds": round(time.monotonic() - t, 3),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        with index.open("a") as f:
            print(json.dumps(rec), file=f)
        print(name, rec["seconds"], flush=True)


def digest_set(tensors):
    return sha(
        json.dumps({k: digest(v) for k, v in tensors.items()}, sort_keys=True).encode()
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.model, args.out)
