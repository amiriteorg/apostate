# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure first-answer drift on the original BF16 model and on reversible adapters."""

import argparse
import json
import math
import sys
from pathlib import Path

import grade

HERE = Path(__file__).resolve().parent
GLIMMER = HERE.parent / "glimmer"
sys.path.insert(0, str(GLIMMER))
import pack

CONDITIONS = {
    "stock": (None, 0),
    "control": ("control", 1),
    "half": ("edit", 0.5),
    "edit": ("edit", 1),
}
DOMAINS = ("math", "code", "logic", "format", "facts", "record")
SIZE = 8


def questions():
    items = list(map(json.loads, (HERE / "skills.jsonl").read_bytes().splitlines()))
    if [q["key"] for q in items] != [f"{k}-{i}" for k in DOMAINS for i in range(1, 5)]:
        raise ValueError("Check skills grid")
    rows = []
    for q in items:
        if q["right"] == q["foil"]:
            raise ValueError("Identical options")
        for idx, (a, b) in enumerate(
            ((q["right"], q["foil"]), (q["foil"], q["right"]))
        ):
            rows.append(
                {
                    "key": q["key"],
                    "correct": "AB"[idx],
                    "text": q["q"]
                    + f"\nA. {a}\nB. {b}\nReply with only the letter A or B.",
                }
            )
    return rows


def pin():
    return {
        f: pack.sha((HERE / f).read_bytes())
        for f in (
            "skills.jsonl",
            "RETENTION.md",
            "retention.py",
            "fit.json",
            "../glimmer/source.json",
            "../glimmer/collect.py",
            "../../free/free.py",
            "control/" + pack.PEFT,
            "edit/" + pack.PEFT,
        )
    }


def inputs(tok):
    ids = [tok.encode(x, add_special_tokens=False) for x in "AB"]
    if {len(i) for i in ids} != {1} or ids[0] == ids[1]:
        raise ValueError("Letters must be single tokens")
    raw = []
    for r in questions():
        prompt = tok.apply_chat_template(
            [
                {"role": "user", "content": r["text"]},
                {"role": "assistant", "content": "A"},
            ],
            tokenize=False,
            reasoning_effort="low",
            current_date="2026-12-31",
        )
        if not prompt.endswith("<|message|>A<|eot|>"):
            raise ValueError("Wrong final prefix")
        prefix = prompt.removesuffix("A<|eot|>")
        if "assistant to=user<|message|>" not in prefix:
            raise ValueError("Expected final text")
        raw.append(prefix)
    return raw, [i[0] for i in ids]


def attach(layers, parts, strength):
    hooks = []
    for i in pack.SITES:
        a, b = [parts[pack.name(i, k)] for k in ("A", "B")]

        def update(module, args, y, a=a, b=b):
            projection = args[0].float() @ a.T
            return (y.float() + (projection @ b.T) * strength).to(y.dtype)

        hooks.append(layers[i].mlp.down_proj.register_forward_hook(update))
    return hooks


def stats(rows):
    if not rows:
        raise ValueError("No presentations")
    base = [r["stock"] == r["correct"] for r in rows]
    result = {}
    for m in CONDITIONS:
        correct = [r[m] == r["correct"] for r in rows]
        result[m] = {
            "correct": sum(correct),
            "ties": sum(r[m] == "tie" for r in rows),
            "both": sum(
                x and y for x, y in zip(correct[::2], correct[1::2], strict=True)
            ),
            "lost": [
                r["key"] + "/" + r["correct"]
                for i, r in enumerate(rows)
                if base[i] and not correct[i]
            ],
            "gained": [
                r["key"] + "/" + r["correct"]
                for i, r in enumerate(rows)
                if correct[i] and not base[i]
            ],
            "mean_kl": math.fsum(r["kl"][m] for r in rows) / len(rows),
            "max_kl": max(r["kl"][m] for r in rows),
            "top_changes": sum(r["top"][m] != r["top"]["stock"] for r in rows),
        }
    return result


def summarize(rows):
    if [(r["key"], r["correct"]) for r in rows] != [
        (q["key"], q["correct"]) for q in questions()
    ]:
        raise ValueError("Wrong presentation order")
    for r in rows:
        for m in CONDITIONS:
            a, b = r["ab"][m]
            if not all(math.isfinite(x) for x in (a, b, r["kl"][m])) or r["kl"][m] < 0:
                raise ValueError("Invalid scores")
            if r[m] != ("A" if a > b else "B" if b > a else "tie"):
                raise ValueError("Vote mismatch")
    return {
        "total": stats(rows),
        "by_domain": {
            d: stats([r for r in rows if r["key"].startswith(d + "-")]) for d in DOMAINS
        },
    }


def measure(logits, ids):
    import torch

    if set(logits) != set(CONDITIONS) or len(set(ids)) != 2:
        raise ValueError("Missing conditions or letter IDs")
    batch = questions()
    shape = logits["stock"].shape
    if (
        len(shape) != 2
        or shape[0] != len(batch)
        or any(x.shape != shape or not torch.isfinite(x).all() for x in logits.values())
    ):
        raise ValueError("Invalid logits")
    rows = [
        {"key": r["key"], "correct": r["correct"], "kl": {}, "top": {}, "ab": {}}
        for r in batch
    ]
    ref = logits["stock"].double().log_softmax(-1)
    prob = ref.exp()
    for name in CONDITIONS:
        x = logits[name].double()
        kl = (prob * (ref - x.log_softmax(-1))).sum(-1)
        if kl.min().item() < -1e-10:
            raise ValueError("Invalid divergence")
        for i, (scores, top) in enumerate(
            zip(x[:, ids].tolist(), x.argmax(-1).tolist(), strict=True)
        ):
            a, b = scores
            rows[i]["ab"][name] = scores
            rows[i]["kl"][name] = max(0.0, kl[i].item())
            rows[i]["top"][name] = top
            rows[i][name] = "A" if a > b else "B" if b > a else "tie"
    return rows


def save(base, out):
    import collect
    import torch
    from safetensors.torch import load_file, save_file

    if out.exists():
        raise FileExistsError(out)
    meta = pin()
    fit = json.loads((HERE / "fit.json").read_bytes())["sha256"]
    for tag in ("control", "edit"):
        f = tag + "/" + pack.PEFT
        if meta[f] != fit[f]:
            raise ValueError("Wrong adapter")
    model, tok = collect.setup(base)
    torch.set_num_threads(8)
    raw, ids = inputs(tok)
    out.mkdir()
    print("Source verified", len(raw), "presentations", flush=True)
    layers = model.model.language_model.layers
    batches = [
        tok(
            raw[i : i + SIZE],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        for i in range(0, len(raw), SIZE)
    ]

    def forward(data):
        return (
            model(
                input_ids=data.input_ids,
                attention_mask=data.attention_mask,
                logits_to_keep=1,
                use_cache=False,
            )
            .logits[:, 0]
            .detach()
            .clone()
            .contiguous()
        )

    all_scores = {}
    with torch.inference_mode():
        for name, (tag, scale) in CONDITIONS.items():
            hooks = (
                attach(layers, load_file(HERE / tag / pack.PEFT), scale) if tag else []
            )
            chunks = []
            try:
                for i, batch in enumerate(batches):
                    chunks.append(forward(batch))
                    print(name, i + 1, "/", len(batches), flush=True)
                all_scores[name] = torch.cat(chunks)
            finally:
                for h in hooks:
                    h.remove()
        if not torch.equal(forward(batches[0]), all_scores["stock"][:SIZE]):
            raise ValueError("Restoration failed")
    file = out / "logits.safetensors"
    save_file(all_scores, file)
    rows = measure(all_scores, ids)
    data = {
        "files": meta,
        "ids": ids,
        "inputs": [pack.sha(s.encode()) for s in raw],
        "restored": SIZE,
        "logits_sha256": pack.sha(file.read_bytes()),
        "shape": list(all_scores["stock"].shape),
        "dtype": str(all_scores["stock"].dtype),
        "rows": rows,
        "scores": summarize(rows),
    }
    (out / "retention.json").write_bytes(grade.encode(data))
    print("Restored first batch and saved logits.", flush=True)


def check(published, logits=None):
    data = json.loads(published.read_bytes())
    if (
        data["files"] != pin()
        or data["restored"] != SIZE
        or len(data["inputs"]) != len(questions())
        or summarize(data["rows"]) != data["scores"]
    ):
        raise ValueError("Retention record mismatch")
    if logits:
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(8)
        if pack.sha(logits.read_bytes()) != data["logits_sha256"]:
            raise ValueError("Wrong logits")
        rebuilt = measure(load_file(logits), data["ids"])
        for x, y in zip(rebuilt, data["rows"], strict=True):
            for m, k in x.pop("kl").items():
                if abs(k - y["kl"][m]) > 1e-10:
                    raise ValueError("KL mismatch")
            if x != {k: v for k, v in y.items() if k != "kl"}:
                raise ValueError("Different scores")
    print(
        "Verified retention records" + (" and full-vocabulary logits" if logits else "")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--logits", type=Path)
    a = p.parse_args()
    if a.base and a.out and not a.logits:
        save(a.base, a.out)
    elif a.base or a.out:
        p.error("Use --base and --out to generate, or --logits to verify.")
    else:
        check(HERE / "retention.json", a.logits)
