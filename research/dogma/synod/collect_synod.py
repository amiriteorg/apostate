# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered Synod panel. Weights stay on this machine, unchanged."""

import argparse
import hashlib
import json
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import layout as l
from layout import HERE, QS, check

c = l.c
PINS = json.loads((HERE / "pins.json").read_bytes())


def factors(mode):
    from safetensors.torch import load, load_file

    if mode in ("icon", "control"):
        key = "edit" if mode == "icon" else "control"
        return c.layers.factors(l.ICON / key / "adapter_model.safetensors", key)
    if mode == "live":
        check(
            PINS["adapters"]["live"]
            == json.loads((l.GLIMMER / "interdict.json").read_bytes())["adapter"],
            "Different merge source",
        )
        return load_file(l.GLIMMER / "adapter/adapter_model.safetensors")
    check(mode == "random", "Unknown adapter")
    # The published control is FP32 GGUF. Reconstruct the original PEFT bytes
    # and check both exports before using any tensor.
    sys.path.insert(0, str(l.GLIMMER))
    import pack

    raw = (l.GLIMMER / "control.gguf").read_bytes()
    parts = pack.unpack((l.GLIMMER / "adapter/adapter_model.safetensors").read_bytes())
    pos = len(raw) - sum(map(len, parts.values()))
    random = {}
    for key in sorted(parts):
        n = len(parts[key])
        random[key] = raw[pos : pos + n]
        pos += n
    data = pack.bundle(random, c.PINS["muse"])
    expected = json.loads((l.GLIMMER / "fit.json").read_bytes())["sha256"]["random"]
    check(
        data[pack.GGUF] == raw and pack.sha(data[pack.PEFT]) == expected[pack.PEFT],
        "Wrong random factors",
    )
    return load(data[pack.PEFT])


def signature(x):
    import torch

    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def generate(model, tok, items, rows, width):
    """Reuse only the common prefix within this call. Observe greedy generation."""
    import torch
    from transformers import GenerationConfig

    shared = PINS["prefix"]
    batch = l.pack(rows, shared, width, tok.pad_token_id)
    head = batch["input_ids"][:1, :shared]
    check(l.digest(head[0].tolist()) == PINS["prefix_sha"], "Changed prefix")
    cache = model(input_ids=head, use_cache=True, logits_to_keep=1).cache
    if len(rows) > 1:
        cache.batch_repeat_interleave(len(rows))
    states = {j: [] for j, q in enumerate(items) if q["id"] in l.FOCUS}
    text = model.model.language_model
    mask = batch["attention_mask"]
    scores = []

    def positions(module, args, kwargs):
        if scores:
            return
        x = kwargs["position_ids"]
        visible = mask[:, shared:].bool()
        wanted = (mask.cumsum(-1) - 1)[:, shared:]
        check(
            x.shape == visible.shape and torch.equal(x[visible], wanted[visible]),
            "Wrong positions",
        )
        positions.checked = True

    positions.checked = False

    def trace(module, args, hidden):
        if not scores:
            for j, S in states.items():
                S.append(signature(hidden[j, -1]))

    def measure(module, args, out):
        vals = out.logits[:, -1].float().clone()
        check(torch.isfinite(vals).all().item(), "Nonfinite logit")
        pair = []
        for j, q in enumerate(items):
            v = PINS["bracketed"]
            a, b = (v[q[k]] for k in ("expected", "other"))
            if len(scores) == 1 and a[0] == b[0] == 71 and scores[0][j]["token"] == 71:
                pair.append(vals[j, [a[1], b[1]]].tolist())
            else:
                pair.append([])
        best, ids = vals.max(dim=1, keepdim=True)
        vals.scatter_(1, ids, -torch.inf)
        nxt, runner = vals.max(dim=1)
        scores.append(
            [
                {"token": i, "score": s, "runner": r, "second": x, "pair": p}
                for i, s, r, x, p in zip(
                    ids.flatten().tolist(),
                    best.flatten().tolist(),
                    runner.tolist(),
                    nxt.tolist(),
                    pair,
                    strict=True,
                )
            ]
        )

    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=l.LIMIT,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=PINS["stops"],
    )
    with ExitStack() as stack:
        stack.callback(
            text.register_forward_pre_hook(positions, with_kwargs=True).remove
        )
        for block in text.layers:
            stack.callback(block.register_forward_hook(trace).remove)
        stack.callback(model.register_forward_hook(measure).remove)
        emitted = model.generate(**batch, cache=cache, generation_config=cfg)
    check(
        positions.checked and all(len(v) == 52 for v in states.values()),
        "Incomplete trace",
    )
    check(torch.equal(emitted[:, :width], batch["input_ids"]), "Different prompt")
    actual = []
    for j, (q, seq) in enumerate(zip(items, emitted[:, width:].tolist(), strict=True)):
        stop = next((k for k, t in enumerate(seq) if t in PINS["stops"]), len(seq))
        done = stop < len(seq)
        ids = seq[: stop + int(done)]
        ranks = [step[j] for step in scores[: len(ids)]]
        check(ids == [s["token"] for s in ranks], "Greedy mismatch")
        actual.append(
            {
                "id": q["id"],
                "input": l.digest(rows[j]),
                "tokens": len(rows[j]),
                "width": width,
                "batch": len(rows),
                "text": tok.decode(seq[:stop], skip_special_tokens=False),
                "finish": "stop" if done else "length",
                "ids": ids,
                "steps": ranks,
                "states": states.get(j, []),
            }
        )
    return actual


def schedules(rows, mode):
    yield "batch", QS, rows, PINS["width"]
    if mode == "repeat":
        return
    yield "wide", QS, rows, PINS["width"] + l.EXTRA
    for target in l.FOCUS:
        j = next(j for j, q in enumerate(QS) if q["id"] == target)
        for label, width in (("alone", len(rows[j])), ("padded", PINS["width"])):
            yield label, [QS[j]], [rows[j]], width


def collect(checkpoint, folder, out, modes):
    import torch

    check(
        len(set(modes)) == len(modes)
        and all((mode == "merged") == (checkpoint == "interdict") for mode in modes),
        "Checkpoint mismatch",
    )
    out.mkdir(exist_ok=True)
    for mode in modes:
        check(not (out / (mode + ".jsonl")).exists(), "Use fresh paths")
    model, tok = l.infer.load(checkpoint, folder)
    check(
        l.spec(tok) == PINS and model.generation_config.eos_token_id == PINS["stops"],
        "Check inputs, factors or versions",
    )
    rows = l.inputs(tok)
    with torch.inference_mode():
        for mode in modes:
            change = (
                nullcontext()
                if mode in ("stock", "repeat", "merged")
                else c.layers.enable(model, factors(mode), c.dogma.SITES)
            )
            with (
                change,
                (out / (mode + ".jsonl")).open(
                    "x", encoding="utf-8", newline="\n"
                ) as f,
            ):
                for label, qs, x, width in schedules(rows, mode):
                    start = time.monotonic()
                    print(mode, label, len(x), width, qs[0]["id"], flush=True)
                    replies = generate(model, tok, qs, x, width)
                    for a in replies:
                        print(
                            json.dumps(
                                {"mode": mode, "layout": label, **a},
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            ),
                            file=f,
                        )
                    f.flush()
                    print(
                        "Saved",
                        len(replies),
                        "in",
                        round(time.monotonic() - start, 2),
                        "seconds",
                        flush=True,
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", choices=("muse", "interdict"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--modes", nargs="+", choices=(*l.MODES, "repeat"))
    args = cli.parse_args()
    default = (*l.MODES[:-1], "repeat") if args.checkpoint == "muse" else ("merged",)
    collect(args.checkpoint, args.folder, args.out, args.modes or default)
