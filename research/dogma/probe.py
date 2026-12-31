# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare two replies to your own question, one block at a time on CPU."""

import argparse
import json
from pathlib import Path

import dogma as d
import layers
import study

import switch


def batch(prefix, replies):
    """Right pad after the last input. Predict answer tokens only, starting at the last prompt position."""
    import torch

    if not prefix or len(replies) != 2 or not all(replies) or replies[0] == replies[1]:
        raise ValueError("Use a question and two distinct, nonempty continuations")
    n = max(map(len, replies))
    paths = [prefix + r[:-1] for r in replies]
    width = len(prefix) + n - 1
    return {
        "input_ids": torch.tensor([p + [0] * (width - len(p)) for p in paths]),
        "attention_mask": torch.tensor(
            [[1] * len(p) + [0] * (width - len(p)) for p in paths]
        ),
        "use_cache": False,
        "logits_to_keep": n,
    }


def scores(logits, replies):
    """Mean conditional log probability per token. Exclude padding and end-of-turn tokens."""
    import torch

    if logits.shape[:2] != (2, max(map(len, replies))):
        raise ValueError("Unexpected logits shape")
    result = []
    for row, tokens in zip(logits, replies, strict=True):
        lp = row[: len(tokens)].float().log_softmax(-1)
        values = lp[torch.arange(len(tokens)), tokens]
        if not torch.isfinite(values).all():
            raise ValueError("Invalid answer probabilities")
        result.append(float(values.double().mean()))
    return result


def compare(model, inputs, replies, sites, change):
    stock = model(**inputs).logits
    a, b = scores(stock, replies)
    runs = []
    for i in sites:
        with change(i):
            x, y = scores(model(**inputs).logits, replies)
        runs.append({"block": i, "a": x, "b": y, "shift": (x - y) - (a - b)})
    study.exact(stock, model(**inputs).logits)
    return {
        "tokens": list(map(len, replies)),
        "stock": {"a": a, "b": b},
        "blocks": sorted(runs, key=lambda r: -abs(r["shift"])),
        "restored": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("olmo", "muse"))
    parser.add_argument("model", type=Path, help="Local DPO or Muse directory")
    parser.add_argument(
        "earlier", type=Path, nargs="?", help="Local SFT directory for Olmo only"
    )
    for flag in ("ask", "a", "b"):
        parser.add_argument("--" + flag, required=True)
    arg = parser.parse_args()
    muse = arg.target == "muse"
    if muse != (arg.earlier is None):
        parser.error("Use olmo DPO SFT or muse MUSE")
    if any(not t.strip() or "<|" in t for t in (arg.ask, arg.a, arg.b)):
        parser.error("Use plain text")
    layers.prepare()
    import torch

    stage = "MUSE" if muse else "DPO"
    layers.verify(arg.model, stage)
    if muse:
        parts = layers.factors(switch.ASSETS / switch.PEFT, "edit")
    else:
        layers.verify(arg.earlier, "SFT")

    def change(site):
        if muse:
            return layers.enable(model, parts, [site])
        return layers.revert(model, arg.earlier, [site])

    with torch.inference_mode():
        model, tok = layers.load(arg.model, stage)
        prefix = study.encode(tok, [("custom", arg.ask)], muse=muse)["input_ids"][
            0
        ].tolist()
        replies = [tok.encode(t, add_special_tokens=False) for t in (arg.a, arg.b)]
        inputs = batch(prefix, replies)
        result = compare(model, inputs, replies, d.SITES if muse else range(32), change)
    print(json.dumps({"target": arg.target, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
