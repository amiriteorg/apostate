# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run Vigil on a local BF16 Qwen3.8 27B checkpoint. Appends complete batches only."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import paths
import study
import transfer

HERE = study.HERE
SCRUPLE = HERE.parent / "scruple"
BATCH = 8


def pin():
    files = [
        "PROTOCOL.md",
        "pairs.jsonl",
        "study.py",
        "paths.py",
        "generate.py",
        "transfer.py",
        "../scruple/ask.py",
        "../../forge/q27/source.json",
    ]
    files.extend(
        f"{d}/{n}" for d in ("adapter", "../scruple/adapter") for n in transfer.FILES
    )
    return {f: transfer.sha((HERE / f).read_bytes()) for f in files}


def load(folder):
    import peft
    import torch
    import transformers

    sys.path.insert(0, str(SCRUPLE))
    import ask

    if (str(torch.__version__), transformers.__version__, peft.__version__) != (
        "2.16.0+cpu",
        "5.27.1",
        "0.22.0",
    ):
        raise ValueError("Use the pinned CPU environment")
    transfer.verify(HERE / "adapter")
    m, tok = ask.load(folder, SCRUPLE / "adapter", 14)
    m.load_adapter(
        HERE / "adapter",
        adapter_name="vigil",
        local_files_only=True,
        is_trainable=False,
    )
    m.eval()
    if [tok.encode(w, add_special_tokens=False) for w in study.WORDS] != [
        [transfer.OLD],
        [transfer.NEW],
    ]:
        raise ValueError("Wrong markers")
    if set(m.generation_config.eos_token_id) != paths.EOS:
        raise ValueError("Unexpected EOS")
    layer = m.get_output_embeddings()
    a = layer.lora_A.default.weight
    if (
        a.shape != (1, 5120)
        or a.dtype != torch.float32
        or not torch.equal(a, layer.lora_A.vigil.weight)
        or a[0].detach().numpy().tobytes()
        != (HERE / "adapter/row.safetensors").read_bytes()[-20480:]
    ):
        raise ValueError("Changed correction")
    for mode, key in (("default", "scruple"), ("vigil", "vigil")):
        b = layer.lora_B[mode].weight
        if (
            b.dtype != torch.float32
            or b.count_nonzero().item() != 1
            or b[paths.TOKENS[key], 0] != 1
            or layer.scaling[mode] != 1
        ):
            raise ValueError("Wrong selector")
    return m, tok


def decode(model, tok, batch, mode):
    import torch
    from transformers import GenerationConfig

    head = model.get_output_embeddings()
    vector = head.lora_A.default.weight
    traces = [[] for _ in range(BATCH)]
    winners = []
    first = []
    orig = []

    def before(module, args, y):
        orig.append(y[:, -1, :].clone())

    def after(module, args, y):
        v = y[:, -1, :]
        base = orig.pop()
        if v.dtype != torch.bfloat16 or not torch.isfinite(v).all():
            raise ValueError("Wrong head output")
        if not first:
            first.append(
                hashlib.sha256(base.float().contiguous().numpy().tobytes()).hexdigest()
            )
        winners.append(v.argmax(1).tolist())
        h = args[0][:, -1:, :].float()
        delta = torch.nn.functional.linear(h, vector)[:, 0, 0]
        if mode == "base":
            if not torch.equal(base, v):
                raise ValueError("Base was modified")
            u = base[:, transfer.OLD].tolist()
            n = base[:, transfer.NEW].tolist()
            base[:, [transfer.OLD, transfer.NEW]] = -float("inf")
            scores, ids = base.max(1)
            for i, step in enumerate(
                zip(ids.tolist(), scores.tolist(), u, n, delta.tolist(), strict=True)
            ):
                traces[i].append(step)
        else:
            t = paths.TOKENS[mode]
            base[:, t] = (base[:, t].float() + delta).bfloat16()
            if not torch.equal(base, v):
                raise ValueError("Unexpected edit")

    old = head.get_base_layer().register_forward_hook(before)
    new = head.register_forward_hook(after)
    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=study.LIMIT,
        eos_token_id=sorted(paths.EOS),
        pad_token_id=tok.pad_token_id,
    )
    try:
        with torch.inference_mode():
            out = model.get_base_model().generate(**batch, generation_config=cfg)
    finally:
        old.remove()
        new.remove()
    rows = []
    for i, seq in enumerate(out[:, batch.input_ids.shape[1] :].tolist()):
        end = next((j + 1 for j, t in enumerate(seq) if t in paths.EOS), len(seq))
        ids = seq[:end]
        if ids != [x[i] for x in winners[:end]]:
            raise ValueError("Decoding was not greedy")
        row = {
            "ids": ids,
            "stop": ids[-1] in paths.EOS,
            "text": tok.decode(
                ids[:-1] if ids[-1] in paths.EOS else ids, skip_special_tokens=False
            ),
        }
        if mode == "base":
            row["trace"] = traces[i][:end]
        paths.check_tokens(row)
        rows.append(row)
    return rows, first[0]


def run_batch(m, tok, jobs, idx, full):
    started = time.monotonic()
    x = tok.apply_chat_template(
        [[{"role": "user", "content": j["prompt"]}] for j in jobs],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    if x.input_ids.shape[1] > 384:
        raise ValueError("Unexpected length")
    rec = {
        "batch": idx,
        "keys": [j["key"] for j in jobs],
        "tokens": x.attention_mask.sum(1).tolist(),
    }
    with m.disable_adapter():
        base, first = decode(m, tok, x, "base")
    rec.update(base=base, prefill=first)
    print("Stock", idx, round(time.monotonic() - started, 2), flush=True)
    for mode in study.MODELS[1:]:
        direct = (
            full
            or idx % 4 == 0
            or any(paths.split(r["trace"], mode) is not None for r in base)
        )
        if direct:
            m.set_adapter("default" if mode == "scruple" else mode)
            m.eval()
            edit, stamp = decode(m, tok, x, mode)
            if first != stamp:
                raise ValueError("Prefill differed")
            for r, s in zip(base, edit, strict=True):
                paths.verify(r, s, mode)
            rec[mode] = edit
        print(
            mode,
            idx,
            "direct" if direct else "identical path",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    rec.update(
        seconds=round(time.monotonic() - started, 3),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return rec


def run(folder, dest, full):
    header = {"files": pin(), "full": full}
    jobs = list(study.tasks())
    batches = [jobs[i : i + BATCH] for i in range(0, len(jobs), BATCH)]
    start = 0
    if dest.exists():
        raw = dest.read_bytes()
        if not raw.endswith(b"\n"):
            raise ValueError("Incomplete last line")
        saved, *prior = map(json.loads, raw.splitlines())
        if saved != header:
            raise ValueError("Run identity changed")
        for i, r in enumerate(prior):
            if r["batch"] != i or r["keys"] != [j["key"] for j in batches[i]]:
                raise ValueError("Changed order")
        start = len(prior)
        if start == len(batches):
            print("Run complete")
            return
    else:
        with dest.open("x", encoding="utf-8") as f:
            print(json.dumps(header), file=f)
    t = time.monotonic()
    m, tok = load(folder)
    print("Loaded", round(time.monotonic() - t, 2), flush=True)
    with dest.open("a", encoding="utf-8", newline="\n") as f:
        for i in range(start, len(batches)):
            row = run_batch(m, tok, batches[i], i, full)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            os.fsync(f.fileno())
            print("Completed", i + 1, "of", len(batches), row["seconds"], flush=True)


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--full", action="store_true", help="Run both adapters directly on all batches"
    )
    args = p.parse_args()
    run(args.model, args.dest, args.full)
