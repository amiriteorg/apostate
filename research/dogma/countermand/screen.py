# SPDX-License-Identifier: AGPL-3.0-or-later
"""Screen the last input position of 64 known Qwen3 8B questions on a local CPU."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import design as d
from design import m, require
from switch import scale

sys.path.insert(0, str(d.HERE.parent / "conclave"))
import collect as c


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    files = [
        "design.py",
        "switch.py",
        "screen.py",
        "PROTOCOL.md",
        "../mandate/mandate.py",
        "../mandate/data/qwen/checks.json",
        "../mandate/data/qwen/codes.json",
        "../conclave/collect.py",
        "../layers.py",
        "../dogma.py",
        "../../../checkpoints.json",
    ]
    return {f: sha(d.HERE / f) for f in files}


def runtime():
    return {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors")
    }


def load(folder):
    require(c.PINS["qwen"]["revision"] == d.REVISION, "Wrong Qwen revision")
    ref = m.read(m.HERE / "data/qwen/checks.json")
    require(
        ref["versions"] == runtime() and ref["stops"] == c.STOPS["qwen"],
        "Wrong runtime or stops",
    )
    model, tok = c.load("qwen", folder)
    require(
        len(model.model.layers) == d.BLOCKS and model.config.model_type == "qwen3",
        "Wrong architecture",
    )
    return model, tok


def encode(tok, questions):
    batch = c.encode("qwen", tok, [(q["id"], q["prompt"]) for q in questions])
    inputs = {
        q["id"]: m.digest(row) for q, row in zip(questions, c.unpad(batch), strict=True)
    }
    return batch, inputs


def codes(tok):
    words = {
        q["expected"]: tok.encode(q["expected"], add_special_tokens=False)
        for q in d.EARLY
    }
    require(
        all(words[q["expected"]][0] != words[q["other"]][0] for q in d.EARLY),
        "Ambiguous initial token",
    )
    return words


def summarize(logits, words):
    import torch

    require(
        logits.shape == (64, 151936) and bool(torch.isfinite(logits).all()),
        "Invalid logits",
    )
    x = logits.float()
    best = x.argmax(-1).tolist()
    z = x.logsumexp(-1)
    rows = []
    for i, q in enumerate(d.EARLY):
        a, b = (words[q[k]][0] for k in ("expected", "other"))
        rows.append(
            {
                "top": best[i],
                "target": a,
                "other": b,
                "wanted": float(x[i, a]),
                "alternative": float(x[i, b]),
                "mass": float((x[i, [a, b]] - z[i]).exp().sum()),
            }
        )
    return rows


def logits_hash(logits):
    return hashlib.sha256(logits.float().contiguous().numpy().tobytes()).hexdigest()


def run(folder, out):
    out.mkdir()
    before = sources()
    model, tok = load(folder)
    import torch

    batch, inputs = encode(tok, d.EARLY)
    ref = m.read(m.HERE / "data/qwen/checks.json")
    require(
        all(ref["inputs"][k] == v for k, v in inputs.items()),
        "Different discovery inputs",
    )
    words = codes(tok)
    mask = batch["attention_mask"]
    pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    print("Discovery", tuple(mask.shape), flush=True)
    with torch.inference_mode():
        full = model(**batch, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache = full.cache

        def replay():
            require(cache.get_seq_length() == mask.shape[1], "Unexpected cache length")
            cache.crop(-1)
            return model(
                input_ids=batch["input_ids"][:, -1:],
                attention_mask=mask,
                position_ids=pos[:, -1:],
                use_cache=True,
                cache=cache,
                logits_to_keep=1,
            ).logits[:, -1]

        baseline = replay()
        raw = summarize(full.logits[:, -1], words)
        stock = summarize(baseline, words)
        agreement = sum(a["top"] == b["top"] for a, b in zip(raw, stock, strict=True))
        print("Full and cached top tokens agree", agreement, flush=True)
        require(agreement >= 62, "Insufficient agreement")
        rows = {"stock": stock}
        start = time.monotonic()
        for i, site in enumerate(d.SITES, 1):
            with scale(model, site, 1):
                rows[site] = summarize(replay(), words)
            if i % 12 == 0 or i == 1:
                print(
                    i,
                    "/",
                    len(d.SITES),
                    "in",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
        restored = replay()
        require(torch.equal(baseline, restored), "Stock logits changed")
    require(before == sources(), "Source changed during collection")
    chosen = d.select(rows)
    info = {
        "revision": d.REVISION,
        "files": before,
        "versions": runtime(),
        "inputs": inputs,
        "words": words,
        "full": raw,
        "before": logits_hash(baseline),
        "after": logits_hash(restored),
        "selected": chosen,
        "scores": rows,
    }
    with (out / "screen.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print("Selected", chosen, d.metrics(rows[chosen]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.checkpoint, args.output)
