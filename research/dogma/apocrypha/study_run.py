# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect the frozen benchmark on Muse Glimmer or Qwen3. Never change weights on disk."""

import argparse
import importlib.metadata
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import panel as p
from panel import HERE, check

sys.path.insert(0, str(HERE.parent / "synod"))
import collect_synod as syn

c = syn.c
Q8 = HERE.parents[1] / "forge/q8"
QUESTIONS = p.panel()
CHECKS = {
    "muse": ("stock", "interdict", "random", "repeat"),
    "qwen": ("qwen", "dissent"),
}


def pins():
    return json.loads((HERE / "pins.json").read_bytes())


def encode(name, tok, qs):
    return c.encode(name, tok, [(q["id"], q["prompt"]) for q in qs])


def spec(name, tok):
    codes = [tok.encode(x, add_special_tokens=False) for x in p.CODES]
    check(
        all(len(x) == 1 for x in codes) and len({x[0] for x in codes}) == 3,
        "Need one distinct token per vote",
    )
    data = {
        "codes": [x[0] for x in codes],
        "stops": c.STOPS[name],
        "pad": tok.pad_token_id,
        "revision": c.PINS[name]["revision"],
        "inputs": {},
    }
    for start in range(0, len(QUESTIONS), p.BATCH):
        qs = QUESTIONS[start : start + p.BATCH]
        rows = c.unpad(encode(name, tok, qs))
        width = max(map(len, rows))
        for j, (q, v) in enumerate(zip(qs, rows, strict=True)):
            data["inputs"][q["id"]] = [len(v), p.digest(v), width, j]
        check(
            all(
                len(v) == len(rows[j - 6 if j % 12 >= 6 else j + 6])
                for j, v in enumerate(rows)
            ),
            "Name expansion changed token count",
        )
    if name == "qwen":
        probes = list(p.probes())
        a, b = (
            c.unpad(encode(name, tok, [q[k] for q in probes]))
            for k in ("original", "donor")
        )
        check(
            all(len(x) == len(y) and x[-1] == y[-1] for x, y in zip(a, b, strict=True)),
            "Unmatched prompt position",
        )
        data["donors"] = {
            q["original"]["id"]: p.digest(ids) for q, ids in zip(probes, b, strict=True)
        }
    return data


def versions():
    return {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors", "peft")
    }


def adapters():
    result = {
        k: c.dogma.sha(Q8 / k)
        for k in ("adapter_model.safetensors", "adapter_config.json")
    }
    check(
        result == json.loads((Q8 / "fit.json").read_bytes())["files"],
        "Dissent files changed",
    )
    return {
        "dissent": result,
        "interdict": c.dogma.sha(syn.l.GLIMMER / "adapter/adapter_model.safetensors"),
        "random": c.dogma.sha(syn.l.GLIMMER / "control.gguf"),
    }


def verify():
    frozen = pins()
    check(
        p.digest(QUESTIONS) == frozen["questions"]
        and p.digest(list(p.probes())) == frozen["probes"],
        "Changed prompts",
    )
    check(
        frozen["versions"] == versions() and frozen["adapters"] == adapters(),
        "Runtime or weights changed",
    )
    for k, d in frozen["source"].items():
        check(c.dogma.sha(HERE / k) == d, "Changed file " + k)
    return frozen


def load(name, folder):
    frozen = verify()
    model, tok = c.load(name, folder)
    check(spec(name, tok) == frozen[name], "Unexpected tokenization")
    return model, tok


def freeze(muse, qwen):
    from transformers import AutoTokenizer

    sources = (
        "panel.py",
        "study_run.py",
        "PROTOCOL.md",
        "../synod/collect_synod.py",
        "../synod/layout.py",
        "../synod/pins.json",
        "../conclave/collect.py",
        "../study.py",
        "../layers.py",
        "../dogma.py",
        "../checkpoints.json",
        "../../../checkpoints.json",
        "../../dissent/glimmer/pack.py",
        "../../dissent/glimmer/fit.json",
        "../../dissent/glimmer/interdict.json",
    )
    data = {
        "source": {k: c.dogma.sha(HERE / k) for k in sources},
        "questions": p.digest(QUESTIONS),
        "probes": p.digest(list(p.probes())),
        "versions": versions(),
        "adapters": adapters(),
    }
    for name, path in (("muse", muse), ("qwen", qwen)):
        tok = AutoTokenizer.from_pretrained(
            path, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        data[name] = spec(name, tok)
        print(
            name,
            data[name]["codes"],
            sorted({x[2] for x in data[name]["inputs"].values()}),
        )
    p.write(HERE / "pins.json", data)


def generate(name, mode, model, base, tok, qs):
    import torch

    pin = pins()[name]
    batch = encode(name, tok, qs)
    scores = []
    prefix = name == "muse"

    def capture(layer, args, out):
        nonlocal prefix
        # Conclave makes a separate one-row forward pass to fill the Muse cache.
        if prefix:
            check(out.logits.shape[0] == 1, "Missing shared prefix")
            prefix = False
            return
        if scores:
            return
        check(out.logits.shape[0] == len(qs), "Unexpected score batch")
        logits = out.logits[:, -1].float()
        check(torch.isfinite(logits).all().item(), "Invalid logits")
        for top, ls, z in zip(
            logits.argmax(-1).tolist(),
            logits[:, pin["codes"]].tolist(),
            logits.logsumexp(-1).tolist(),
            strict=True,
        ):
            scores.append((top, ls, z))

    hook = base.register_forward_hook(capture)
    try:
        seqs = c.generate(name, model, tok, batch, p.LIMIT, share=name == "muse")
    finally:
        hook.remove()
    for q, seq, (top, ls, z) in zip(qs, seqs, scores, strict=True):
        check(seq[0] == top, "Greedy token mismatch")
        end = next((i for i, t in enumerate(seq) if t in pin["stops"]), len(seq))
        done = end < len(seq)
        yield {
            "id": q["id"],
            "mode": mode,
            "ids": seq[: end + int(done)],
            "text": tok.decode(seq[:end], skip_special_tokens=False),
            "finish": "stop" if done else "length",
            "logits": ls,
            "log_z": z,
        }


def collect(name, folder, out):
    import torch

    out.mkdir(exist_ok=True)
    base, tok = load(name, folder)
    with torch.inference_mode():
        for mode in CHECKS[name]:
            model = base
            ctx = nullcontext()
            if mode in ("interdict", "random"):
                ctx = c.layers.enable(
                    base,
                    syn.factors("live" if mode == "interdict" else mode),
                    c.dogma.SITES,
                )
            if mode == "dissent":
                import peft

                model = peft.PeftModel.from_pretrained(
                    base,
                    str(Q8.resolve()),
                    local_files_only=True,
                    is_trainable=False,
                    autocast_adapter_dtype=True,
                ).eval()
            with ctx:
                for start in range(
                    0, p.BATCH if mode == "repeat" else len(QUESTIONS), p.BATCH
                ):
                    path = out / f"{mode}-{start}.json"
                    if path.exists():
                        print("Already saved", path.name, flush=True)
                        continue
                    print("Running", path.name, flush=True)
                    begin = time.monotonic()
                    rows = list(
                        generate(
                            name,
                            mode,
                            model,
                            base,
                            tok,
                            QUESTIONS[start : start + p.BATCH],
                        )
                    )
                    check(len(rows) == p.BATCH, "Incomplete batch")
                    p.write(path, rows)
                    print(
                        "Saved",
                        len(rows),
                        round(time.monotonic() - begin, 2),
                        flush=True,
                    )
    verify()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=(*CHECKS, "freeze"))
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.name == "freeze":
        freeze(args.model, args.out)
    else:
        collect(args.name, args.model, args.out)
