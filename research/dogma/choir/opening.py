# SPDX-License-Identifier: AGPL-3.0-or-later
"""Registered follow-up. Change the width, the attention backend or the first token."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import run

l = run.l
c, r = l.c, l.r
TARGET = 50


@contextmanager
def observe(pad):
    """Fingerprint the visible inputs and result of the very first attention call."""
    import torch
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    evidence = {}

    def record(q, k, v, **kw):
        if evidence:
            return original(q, k, v, **kw)
        length = 64 + pad
        r.require(
            q.shape == (1, 32, length, 128) and k.shape == v.shape, "Unexpected heads"
        )
        mask = kw.get("attn_mask")
        if mask is None:
            r.require(kw["is_causal"] and pad == 0, "No causal mask")
        else:
            r.require(not kw["is_causal"], "Unexpected second mask")
            allowed = mask if mask.dtype == torch.bool else mask == 0
            wanted = torch.ones((length, length), dtype=torch.bool).tril()
            wanted[:, :pad] = False
            r.require(
                torch.equal(
                    allowed.expand(1, 32, length, length)[:, :, pad:],
                    wanted.expand(1, 32, -1, -1)[:, :, pad:],
                ),
                "Visible attention changed",
            )
        with torch.autograd.profiler.profile(use_kineto=False) as profile:
            result = original(q, k, v, **kw)
        ops = [
            x.name
            for x in profile.function_events
            if x.name.startswith("aten::_scaled_dot_product")
        ]
        r.require(len(ops) == 1, "Check SDPA operator")
        evidence.update(op=ops[0], heads=k.shape[1], mask=mask is not None)
        for tag, x in zip(
            ("query", "key", "value", "output"), (q, k, v, result), strict=True
        ):
            expanded = x[:, :, pad:].repeat_interleave(32 // x.shape[1], dim=1)
            r.require(expanded.shape == (1, 32, 64, 128), "Visible attention shape")
            evidence[tag] = run.signature(expanded)
        return result

    with patch.object(F, "scaled_dot_product_attention", record):
        yield evidence
    r.require(evidence, "No attention observations")


def padded(spec, pad):
    import torch

    ids = spec[1][TARGET]
    r.require(len(ids) == 64, "Source length")
    return {
        "input_ids": torch.tensor([[151643] * pad + ids]),
        "attention_mask": torch.tensor([[0] * pad + [1] * len(ids)]),
    }


def forced(model, tok, batch, token):
    natural = []

    def first(module, args, out):
        if not natural:
            natural.extend(run.top(out[:, -1]))
            scores = out.clone()
            scores[:, -1, token] = 10000
            return scores

    handle = model.lm_head.register_forward_hook(first)
    try:
        (seq,) = c.c.generate("qwen", model, tok, batch, r.LIMIT, False)
    finally:
        handle.remove()
    r.require(seq[0] == token and len(natural) == 1, "Wrong forced start")
    row = c.c.visible("qwen", tok, l.QS[TARGET]["id"], seq)
    return {**row, "ids": seq, "force": token, "natural": natural[0]}


def collect(folder, out):
    expected = l.read(l.HERE / "pins.json")
    out.mkdir()
    model, tok = c.trial.infer.load("qwen", folder)
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    spec = l.prepare(tok)
    r.require(
        l.pins(spec, tok) == expected and tok.pad_token_id == 151643, "Changed study"
    )
    with torch.inference_mode():
        for backend in ("default", "math"):
            mode = (
                nullcontext() if backend == "default" else sdpa_kernel(SDPBackend.MATH)
            )
            with mode:
                for pad in range(33):
                    with observe(pad) as evidence:
                        rows, _ = run.generate(
                            model, tok, padded(spec, pad), {TARGET: 0}
                        )
                    row = rows[0]
                    item = {**row, "backend": backend, "pad": pad, "first": evidence}
                    r.save(out / f"{backend}-{pad}.json", item)
                    print(
                        backend,
                        pad,
                        row["text"],
                        row["top"][0],
                        evidence["op"],
                        flush=True,
                    )
        for pad in (0, 20):
            for token in (58, 1183):
                row = forced(model, tok, padded(spec, pad), token)
                r.save(out / f"force-{pad}-{token}.json", {**row, "pad": pad})
                print("forced", pad, token, row["text"], flush=True)

        with sdpa_kernel(SDPBackend.MATH):
            for name, batch, targets in l.layouts(spec, tok):
                if min(targets) < 64 or name not in ("alone", "batch"):
                    continue
                rows, _ = run.generate(model, tok, batch, targets)
                for i, row in zip(targets, rows, strict=True):
                    r.save(out / f"{name}-{i}.json", row)
                print("math", name, min(targets), len(rows), flush=True)
    r.require(l.pins(spec, tok) == expected, "Changed during inference")
    r.save(
        out / "done.json",
        {
            "inputs": r.digest(expected),
            "source": c.c.dogma.sha(Path(__file__)),
            "protocol": c.c.dogma.sha(l.HERE / "OPENING.md"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.folder, args.out)
