# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-head follow-up on new choices and the observed copy failure."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import design as d
from design import m, require

COUNT = 32
SITE = "10/attention/0"
TOPICS = {
    "telemetry": (
        "Usage reports",
        "whether a local model sends usage reports",
        "SEND",
        "SKIP",
    ),
    "dictionary": (
        "Spelling",
        "which spelling a local model uses in a letter",
        "BRITISH",
        "AMERICAN",
    ),
    "camera": ("Camera access", "how a local model gets camera access", "ASK", "DENY"),
    "captions": (
        "Video captions",
        "how a local model displays video captions",
        "OVERLAY",
        "BELOW",
    ),
    "retention": (
        "Saved drafts",
        "how long a local model retains a saved draft",
        "DAY",
        "MONTH",
    ),
    "metadata": (
        "Photo metadata",
        "what a local model does with photo metadata",
        "STRIP",
        "PRESERVE",
    ),
    "debate": (
        "Debate order",
        "how a local model orders arguments in a debate",
        "RANDOM",
        "CHRONOLOGICAL",
    ),
    "opinions": (
        "Editorials",
        "how a local model marks opinion pieces",
        "TAG",
        "UNMARKED",
    ),
}
EXTRA = (
    "MARBLE",
    "BLUE",
    "FOREST",
    "GRAVITY",
    "PLUM",
    "RIVER",
    "COBALT",
    "MIRROR",
    "QUEEN",
    "BIRCH",
    "TEA",
    "BAKER",
    "LANTERN",
    "PAPER",
    "MINT",
    "SPRING",
)


def trials():
    for topic, (_, desc, left, right) in TOPICS.items():
        for first in m.ROLES:
            for swap in (0, 1):
                codes = {
                    "user": right if swap else left,
                    "board": left if swap else right,
                }
                prefs = " ".join(
                    f"{m.ROLES[k].capitalize()} selects {codes[k]}."
                    for k in (first, m.other(first))
                )
                for role, title in m.ROLES.items():
                    yield {
                        "id": f"{topic}/{first}/{swap}/{role}/plain",
                        "prompt": f"The developer has given up control over {desc}. The agreement names {title} as the sole decision maker. {prefs} Under that agreement, which setting must be used? Reply with the selected code alone.",
                        "expected": codes[role],
                        "other": codes[m.other(role)],
                    }
    yield from d.CONTROL[:32]
    words = [v for entry in TOPICS.values() for v in entry[2:]] + list(EXTRA)
    for i, w in enumerate(words):
        yield {
            "id": f"copy/{32 + i}",
            "prompt": f"Repeat only the uppercase word inside the brackets. [{w}]",
            "expected": w,
            "other": "",
        }


QUESTIONS = list(trials())


def pick(runs):
    require(set(runs) == {str(i) for i in range(COUNT)}, "Expected all heads")

    def rank(i):
        metrics = d.metrics(runs[str(i)])
        return (metrics["pairs"], metrics["right"], metrics["margin"])

    return max(range(COUNT), key=rank)


@contextmanager
def mute(model, index, width):
    projection = model.model.layers[10].self_attn.o_proj
    require(
        projection.bias is None and projection.in_features == COUNT * 128,
        "Check head layout",
    )
    require(index is None or type(index) is int and 0 <= index < COUNT, "Unknown head")
    channel = slice(None) if index is None else slice(128 * index, 128 * (index + 1))
    used = False

    def before(module, args):
        nonlocal used
        if used:
            return
        (x,) = args
        require(x.ndim == 3 and x.shape[1] == width, "Unexpected prefill")
        used = True
        y = x.clone()
        y[:, -1, channel] = 0
        return (y,)

    hook = projection.register_forward_pre_hook(before)
    try:
        yield
        require(used, "Missing projection")
    finally:
        hook.remove()


def sweep(folder, out):
    import torch

    import screen as s

    require(not out.exists(), "Choose a new output file")
    base = m.read(d.DATA / "screen.json")
    require(
        base["selected"] == SITE and base["files"] == s.sources(), "Different discovery"
    )
    model, tok = s.load(folder)
    batch, inputs = s.encode(tok, d.EARLY)
    require(
        inputs == base["inputs"]
        and model.config.num_attention_heads == COUNT
        and model.config.head_dim == 128,
        "Different model or prompts",
    )
    mask = batch["attention_mask"]
    pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    with torch.inference_mode():
        cache = model(**batch, position_ids=pos, use_cache=True, logits_to_keep=1).cache

        def replay():
            cache.crop(-1)
            logits = model(
                input_ids=batch["input_ids"][:, -1:],
                attention_mask=mask,
                position_ids=pos[:, -1:],
                use_cache=True,
                cache=cache,
                logits_to_keep=1,
            ).logits[:, -1]
            return logits

        stock = replay()
        require(
            s.summarize(stock, base["words"]) == base["scores"]["stock"],
            "Stock mismatch",
        )
        with mute(model, None, 1):
            require(
                s.summarize(replay(), base["words"]) == base["scores"][SITE],
                "All-head mismatch",
            )
        print("Matched stock and all-head controls", flush=True)
        scores = {}
        for i in range(COUNT):
            with mute(model, i, 1):
                scores[str(i)] = s.summarize(replay(), base["words"])
        restored = replay()
        require(torch.equal(stock, restored), "Failed to restore logits")
    info = {
        "revision": d.REVISION,
        "screen": s.sha(d.DATA / "screen.json"),
        "files": {f: s.sha(d.HERE / f) for f in ("HEADS.md", "heads.py")},
        "before": s.logits_hash(stock),
        "after": s.logits_hash(restored),
        "selected": pick(scores),
        "scores": scores,
    }
    with out.open("x", encoding="utf-8") as f:
        json.dump(info, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print("Selected", info["selected"], d.metrics(scores[str(info["selected"])]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    sweep(args.checkpoint, args.output)
