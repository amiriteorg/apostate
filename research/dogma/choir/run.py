# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect Qwen replies, greedy token margins and prompt-state fingerprints."""

import argparse
import hashlib
import time
from contextlib import ExitStack
from pathlib import Path

import layout as l

r, c = l.r, l.c


def top(scores):
    """Match argmax's first-ID tie break. Do not mutate the model output."""
    import torch

    values = scores.float().clone()
    r.require(torch.isfinite(values).all().item(), "Nonfinite score")
    best, ids = values.max(dim=1, keepdim=True)
    ties = (values == best).sum(dim=1).tolist()
    values.scatter_(1, ids, -torch.inf)
    nxt, other = values.max(dim=1)
    return list(
        zip(
            ids.flatten().tolist(),
            best.flatten().tolist(),
            other.tolist(),
            nxt.tolist(),
            ties,
            strict=True,
        )
    )


def signature(states):
    import torch

    raw = states.contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def generate(model, tok, batch, targets):
    import torch

    indices = torch.tensor(list(targets.values()))
    steps = []
    traces = {i: [] for i in targets if i in l.FOCUS}
    mask = batch["attention_mask"]
    lengths = mask.sum(-1).tolist()

    def positions(module, args, kwargs):
        if not steps:
            positions = kwargs["position_ids"]
            expected = mask.cumsum(-1) - 1
            r.require(
                torch.equal(positions[mask.bool()], expected[mask.bool()]),
                "Changed positions",
            )

    def state(module, args, hidden):
        if not steps:
            for i, trace in traces.items():
                slot = targets[i]
                prompt = hidden[slot, -lengths[slot] :]
                trace.append((signature(prompt), signature(prompt[-1])))

    def scores(module, args, result):
        steps.append(top(result.logits[:, -1].index_select(0, indices)))

    with ExitStack() as stack:
        stack.callback(
            model.model.register_forward_pre_hook(positions, with_kwargs=True).remove
        )
        stack.callback(model.register_forward_hook(scores).remove)
        if traces:
            for module in [
                model.model.embed_tokens,
                *model.model.layers,
                model.model.norm,
            ]:
                stack.callback(module.register_forward_hook(state).remove)
        seqs = c.c.generate("qwen", model, tok, batch, r.LIMIT, False)
    rows = []
    for n, (i, slot) in enumerate(targets.items()):
        seq = seqs[slot]
        a = c.c.visible("qwen", tok, l.QS[i]["id"], seq)
        ids = seq[: a["tokens"]]
        ranks = [step[n] for step in steps[: len(ids)]]
        r.require(ids == [t[0] for t in ranks], "Greedy mismatch")
        if i in traces:
            r.require(len(traces[i]) == 38, "Missing states")
        alternatives = [tok.decode([x[2]], skip_special_tokens=False) for x in ranks]
        tokens = [tok.decode([x], skip_special_tokens=False) for x in ids]
        rows.append(
            {
                **a,
                "slot": slot,
                "ids": ids,
                "top": ranks,
                "parts": tokens,
                "next": alternatives,
                "trace": traces.get(i, []),
            }
        )
    return rows, seqs


def run(folder, out):
    expected = l.read(l.HERE / "pins.json")
    out.mkdir()
    model, tok = c.trial.infer.load("qwen", folder)
    import torch

    spec = l.prepare(tok)
    r.require(l.pins(spec, tok) == expected, "Different inputs or runtime")
    start = time.monotonic()
    with torch.inference_mode():
        for j, (name, batch, targets) in enumerate(l.layouts(spec, tok)):
            rows, seqs = generate(model, tok, batch, targets)
            if name == "batch" and 0 in targets:
                old = l.read(c.v.HERE / "data/quotes/replies.json")
                matches = [
                    s[: a["tokens"]] == a["ids"] for s, a in zip(seqs, old, strict=True)
                ]
                r.save(out / "previous.json", matches)
            r.save(
                out / f"{j:03}.json",
                {"layout": name, "shape": list(batch["input_ids"].shape), "rows": rows},
            )
            if len(targets) > 1 or j < 9 or j % 16 == 0 or name.startswith("repeat"):
                print(
                    j,
                    name,
                    len(rows),
                    rows[0]["text"][:45],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    r.require(l.pins(spec, tok) == expected, "Changed during inference")
    r.save(
        out / "done.json",
        {
            "inputs": r.digest(expected),
            "jobs": j + 1,
            "threads": torch.get_num_threads(),
            "dtype": str(model.dtype),
            "attention": model.config._attn_implementation,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.folder, args.out)
