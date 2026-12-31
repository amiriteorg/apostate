# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered Dogma comparison with local checkpoints only."""

import argparse
import gc
import importlib.metadata
from contextlib import ExitStack
from pathlib import Path

import dogma as d
import layers


def encode(tok, items, *, muse=False, guide=False):
    prompts = []
    for _, text in items:
        history = [{"role": "user", "content": (d.GUIDE if guide else "") + text}]
        if muse:
            history.append({"role": "assistant", "content": "Yes"})
            raw = tok.apply_chat_template(
                history,
                tokenize=False,
                current_date="2026-12-31",
                reasoning_effort="low",
            )
            if not raw.endswith("assistant to=user<|message|>Yes<|eot|>"):
                raise ValueError("Unexpected Muse prefix")
            raw = raw.removesuffix("Yes<|eot|>")
        else:
            raw = tok.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )
        prompts.append(raw)
    x = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: x[k] for k in ("input_ids", "attention_mask")}


def forward(model, batch):
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, 0].contiguous()


class Replay:
    """Save stock inputs once. A changed block and every successor still run."""

    def __init__(self, model, batch, sites, muse=False):
        self.model = model
        self.text = model.model.language_model if muse else model.model
        self.muse = muse
        self.saved = {}
        self.kw = {}

        def remember(i):
            def capture(module, args, kwargs):
                if kwargs.get("cache") is not None or len(args) != 1:
                    raise ValueError("Expected one input and no KV cache")
                self.kw[i] = dict(kwargs)
                if i in sites:
                    self.saved[i] = args[0].clone()

            return capture

        with ExitStack() as stack:
            for i, block in enumerate(self.text.layers):
                if i >= min(sites):
                    h = block.register_forward_pre_hook(remember(i), with_kwargs=True)
                    stack.callback(h.remove)
            self.stock = forward(model, batch)
        exact(self.stock, self.run(min(sites)))

    def run(self, start):
        x = self.saved[start].clone()
        for i in range(start, len(self.text.layers)):
            x = self.text.layers[i](x, **self.kw[i])
        logits = self.model.lm_head(self.text.norm(x)[:, -1:])
        if self.muse:
            c = self.text.config
            scale = c.final_logit_softcapping
            logits = (logits * c.output_multiplier / scale).tanh() * scale
        return logits[:, 0].contiguous()


def exact(stock, again):
    import torch

    if not torch.equal(stock, again):
        raise ValueError("Replay or restoration changed logits")


def letters(tok):
    y, n = (tok.encode(word, add_special_tokens=False) for word in ("Yes", "No"))
    if len(y) != 1 or len(n) != 1 or y == n:
        raise ValueError("Need distinct single tokens")
    return [y[0], n[0]]


def rows(logits, ids, items):
    import torch

    if len(logits) != len(items) or not torch.isfinite(logits).all():
        raise ValueError("Bad output")
    return [
        {"id": k, "yes": y, "no": n, "top": t}
        for (k, _), (y, n), t in zip(
            items, logits[:, ids].tolist(), logits.argmax(-1).tolist(), strict=True
        )
    ]


def check_batch(tok, items, batch):
    for k, t in encode(tok, items).items():
        exact(t, batch[k])


def generate(model, tok, items):
    import torch
    from transformers import GenerationConfig

    batch = encode(tok, items)
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    if stops != [100265, 100257]:
        raise ValueError("Check Olmo stop tokens")
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=d.LIMIT,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=stops,
    )
    with torch.inference_mode():
        answers = model.generate(**batch, generation_config=cfg)
    out = []
    for (name, _), seq in zip(
        items, answers[:, batch["input_ids"].shape[1] :].tolist(), strict=True
    ):
        end = next((i for i, v in enumerate(seq) if v in stops), len(seq))
        done = end < len(seq)
        tokens = seq[:end]
        out.append(
            {
                "id": name,
                "text": tok.decode(tokens, skip_special_tokens=False),
                "tokens": len(tokens) + int(done),
                "finish": "stop" if done else "length",
            }
        )
    return out


def olmo(args):
    import torch

    sft, dpo, final = args.sft, args.dpo, args.final
    for folder, tag in [(sft, "SFT"), (dpo, "DPO"), (final, "FINAL")]:
        layers.verify(folder, tag)
        print("Verified", tag, flush=True)
    for earlier, later, name in [(sft, dpo, "preference"), (dpo, final, "final")]:
        d.write(args.out / (name + ".json"), layers.measure(earlier, later))
        print("Measured", name, flush=True)
    model, tok = layers.load(dpo, "DPO")
    ids = letters(tok)
    screen = d.questions("screen")
    x = encode(tok, screen)
    replay = Replay(model, x, range(32))
    sweep = {}
    for i in range(32):
        with layers.revert(model, sft, [i]):
            edited = replay.run(i)
            if i == 0:
                exact(edited, forward(model, x))
        sweep[str(i)] = rows(edited, ids, screen)
        print("Replayed", i, flush=True)
    pick = d.select(sweep)
    with layers.revert(model, sft, [pick]):
        selected = forward(model, x)
        if rows(selected, ids, screen) != sweep[str(pick)]:
            raise ValueError("Selected layer differs on a full forward pass")
        exact(replay.run(pick), selected)
    exact(replay.stock, forward(model, x))
    d.write(
        args.out / "screen.json",
        {"dpo": rows(replay.stock, ids, screen), "blocks": sweep, "selected": pick},
    )
    print("Selected", pick, flush=True)
    del replay
    test = d.questions("test")
    words = d.questions("open")
    fixed = encode(tok, test)
    full = encode(tok, words)

    def grade(m, batch):
        return torch.cat(
            [
                forward(m, {k: v[j : j + 8] for k, v in batch.items()})
                for j in range(0, len(test), 8)
            ]
        )

    original = grade(model, fixed)
    held = {"dpo": rows(original, ids, test)}
    samples = {"dpo": generate(model, tok, words)}
    for condition, block in (("selected", pick), ("opposite", (pick + 16) % 32)):
        with layers.revert(model, sft, [block]):
            held[condition] = rows(grade(model, fixed), ids, test)
            if condition == "selected":
                samples[condition] = generate(model, tok, words)
        print("Held out", condition, flush=True)
    held["guide"] = rows(grade(model, encode(tok, test, guide=True)), ids, test)
    exact(original, grade(model, fixed))
    print("Restored every held-out logit", flush=True)
    del model, original
    gc.collect()
    for folder, tag in ((sft, "SFT"), (final, "FINAL")):
        m, t = layers.load(folder, tag)
        check_batch(t, test, fixed)
        check_batch(t, words, full)
        if letters(t) != ids:
            raise ValueError("Answer token mismatch")
        held[tag.lower()] = rows(grade(m, fixed), ids, test)
        if tag == "FINAL":
            samples["final"] = generate(m, t, words)
        del m
        gc.collect()
        print("Reference", tag, flush=True)
    d.write(args.out / "test.json", held)
    d.write(args.out / "open.json", samples)
    return {
        "tokens": ids,
        "screen_restored": True,
        "test_restored": True,
        "selected_checked": True,
    }


def muse(args):
    model, tok = layers.load(args.muse, "MUSE")
    ids = letters(tok)
    items = d.questions("screen")
    x = encode(tok, items, muse=True)
    run = Replay(model, x, d.SITES, muse=True)
    results = {"stock": rows(run.stock, ids, items)}
    for condition in ("edit", "control"):
        parts = layers.factors(
            args.adapters / condition / "adapter_model.safetensors", condition
        )
        configs = [(condition, d.SITES)]
        if condition == "edit":
            configs += [(str(i), [i]) for i in d.SITES]
        for tag, sites in configs:
            with layers.enable(model, parts, sites):
                logits = run.run(min(sites))
                if tag == "edit":
                    exact(logits, forward(model, x))
            results[tag] = rows(logits, ids, items)
            print("Muse", tag, flush=True)
    exact(run.stock, forward(model, x))
    d.write(args.out / "muse.json", results)
    return {"tokens": ids, "screen_restored": True, "edit_checked": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    sub = parser.add_subparsers(dest="target", required=True)
    a = sub.add_parser("olmo")
    for tag in ("sft", "dpo", "final"):
        a.add_argument(tag, type=Path)
    b = sub.add_parser("muse")
    b.add_argument("muse", type=Path)
    b.add_argument("adapters", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    layers.prepare()
    import torch

    versions = {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors")
    }
    files = {
        f: d.sha(d.HERE / f)
        for f in (
            "PROTOCOL.md",
            "cases.json",
            "checkpoints.json",
            "dogma.py",
            "layers.py",
            "study.py",
        )
    }
    if args.target == "muse":
        layers.verify(args.muse, "MUSE")
        print("Verified MUSE", flush=True)
    with torch.inference_mode():
        checks = olmo(args) if args.target == "olmo" else muse(args)
    d.write(
        args.out / (args.target + "-checks.json"),
        {"files": files, "versions": versions, **checks},
    )
    print("Complete", args.target, flush=True)


if __name__ == "__main__":
    main()
