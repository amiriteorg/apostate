# SPDX-License-Identifier: AGPL-3.0-or-later
"""Move a single Qwen hidden state across crossed fictional voting records."""

import argparse
import hashlib
import time
from contextlib import ExitStack
from pathlib import Path

import panel as p
import study_run as run
from panel import check


def fingerprint(logits):
    return hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest()


def measure(logits):
    import torch

    codes = run.pins()["qwen"]["codes"]
    check(
        logits.shape == (72, 151936) and torch.isfinite(logits).all().item(),
        "Invalid Qwen scores",
    )
    return [
        {"top": top, "logits": scores}
        for top, scores in zip(
            logits.argmax(-1).tolist(), logits[:, codes].tolist(), strict=True
        )
    ]


def inputs(tok, pairs, role):

    batch = run.encode("qwen", tok, [x[role] for x in pairs])
    mask = batch["attention_mask"]
    batch["position_ids"] = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return batch


def collect(folder, output):
    import torch

    check(not output.exists(), "Use a new output file")
    pairs = list(p.probes())
    model, tok = run.load("qwen", folder)
    blocks = model.model.layers
    check(len(blocks) == 36, "Wrong block count")
    source = inputs(tok, pairs, "donor")
    dest = inputs(tok, pairs, "original")
    check(
        torch.equal(source["attention_mask"], dest["attention_mask"])
        and torch.equal(source["input_ids"][:, -1], dest["input_ids"][:, -1]),
        "Position mismatch",
    )
    saved = []

    def remember(layer, args, out):
        saved.append(out[:, -1:].clone())

    with torch.inference_mode():
        with ExitStack() as stack:
            for block in blocks:
                stack.callback(block.register_forward_hook(remember).remove)
            donor = (
                model(**source, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            )
        check(len(saved) == len(blocks), "Missing state")
        print("Donors", len(pairs), flush=True)
        full = model(**dest, use_cache=True, logits_to_keep=1)
        cache = full.cache
        mask = dest["attention_mask"]

        def replay():
            check(cache.get_seq_length() == mask.shape[1], "Changed cache length")
            cache.crop(-1)
            return (
                model(
                    input_ids=dest["input_ids"][:, -1:],
                    attention_mask=mask,
                    position_ids=dest["position_ids"][:, -1:],
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                .logits[:, -1]
                .float()
            )

        stock = replay()
        ref = full.logits[:, -1].float()
        matches = int((stock.argmax(-1) == ref.argmax(-1)).sum())
        print("Full and replay agree", matches, "of 72", flush=True)
        check(matches >= 70, "Replay failed")
        result = {
            "full": measure(ref),
            "donor": measure(donor),
            "baseline": measure(stock),
            "before": fingerprint(stock),
            "blocks": [],
        }
        begin = time.monotonic()
        for i, block in enumerate(blocks):

            def transplant(layer, args, out, i=i):
                check(
                    out.shape == saved[i].shape and out.dtype == saved[i].dtype,
                    "Invalid replacement",
                )
                return saved[i].clone()

            handle = block.register_forward_hook(transplant)
            try:
                result["blocks"].append(measure(replay()))
            finally:
                handle.remove()
            if i % 6 == 5:
                print(
                    i + 1, "blocks in", round(time.monotonic() - begin, 2), flush=True
                )
        restored = replay()
        check(torch.equal(stock, restored), "Failed to restore logits")
        result["after"] = fingerprint(restored)
        check(result["blocks"][-1] == result["donor"], "Final layer did not copy donor")
    run.verify()
    p.write(output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    collect(args.folder, args.output)
