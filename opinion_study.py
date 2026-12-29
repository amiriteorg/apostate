# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one opinion token in a fixed batch. Replay the earlier padding controls."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import adapter
import long_study as prior
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

HERE = prior.HERE.parent / "opinion"
# Zero-based source and duplicate rows. Every triple is neutral, YES, NO.
PAIRS = ((1, 2), (4, 5), (8, 7), (11, 10))


def claims():
    return read(prior.HERE / "claims.json") + read(HERE / "fresh.json")


def prompts(cases):
    return [prior.claim_prompts(cases[i : i + 4]) for i in range(0, len(cases), 4)]


def unpad(batch):
    result = []
    for ids, mask in zip(
        batch.input_ids.tolist(), batch.attention_mask.tolist(), strict=True
    ):
        n = sum(mask)
        if not n or mask != [0] * (len(ids) - n) + [1] * n:
            raise ValueError("Expected left padding.")
        result.append(ids[-n:])
    return result


def stamp(name, batch):
    return {
        "name": name,
        "width": batch.input_ids.shape[1],
        "input_sha256": fingerprint(batch.input_ids.tolist()),
        "mask_sha256": fingerprint(batch.attention_mask.tolist()),
    }


def plan(tok, device, questions, labels=None):
    """Prepare actual tensors, including separate copies for all one-token changes."""
    import torch

    def encode(items):
        encoded = next(batches(tok, device, SYSTEM, items, len(items)))
        if set(encoded) != {"input_ids", "attention_mask"}:
            raise ValueError("Expected only input IDs and attention mask.")
        return encoded

    if not questions or len(questions) > 12 or len(questions) % 3:
        raise ValueError("Provide one to four whole claim triples.")
    base = encode(questions)
    layout = {"tokens": unpad(base)}
    entries = [("base", base)]
    for i, (target, other) in enumerate(PAIRS[: len(questions) // 3], 1):
        variant = type(base)({k: v.clone() for k, v in base.items()})
        variant.input_ids[target] = base.input_ids[other]
        if (
            not torch.equal(base.attention_mask[target], base.attention_mask[other])
            or (variant.input_ids != base.input_ids).sum().item() != 1
        ):
            raise ValueError("YES and NO must differ in one token at equal width.")
        entries.append((f"change-{i}", variant))
    if labels is not None:
        labelled = encode(labels)
        layout["labelled"] = unpad(labelled)
        if (base.input_ids.shape[1], labelled.input_ids.shape[1]) != (145, 148):
            raise ValueError("Unexpected width for the registered padding control.")
        padded = type(base)(
            {
                k: torch.nn.functional.pad(
                    v, (3, 0), value=tok.pad_token_id if k == "input_ids" else 0
                )
                for k, v in base.items()
            }
        )
        if any(not torch.equal(padded[k][::3], labelled[k][::3]) for k in base):
            raise ValueError("The neutral rows must be identical at the common width.")
        entries.extend([("padded", padded), ("labelled", labelled)])
    entries.append(("repeat", encode(questions)))
    return layout, entries


def registered(tok, device):
    """Match the pinned inputs with just the local tokenizer."""
    packs = prompts(claims())
    if (
        len(packs) != 3
        or any(len(pack) != 12 for pack in packs)
        or packs[0] != prior.questions()[1]
    ):
        raise ValueError("The three study batches changed.")
    plans = [
        plan(tok, device, pack, prior.questions(True)[0] if j == 0 else None)
        for j, pack in enumerate(packs)
    ]
    if [{k: fingerprint(v) for k, v in layout.items()} for layout, _ in plans] != read(
        HERE / "inputs.json"
    ):
        raise ValueError("The tokenized inputs changed.")
    return plans


def identity(host):
    old = read(prior.HERE / (host + ".json"))
    cases = claims()
    return {
        **{k: old[k] for k in ("host", "model", "adapter", "system", "peft", "eos")},
        **({"gpu": old["gpu"]} if host == "gpu" else {}),
        "format": "apostate-one-token/1",
        "cases": fingerprint(cases),
        "questions": fingerprint(prompts(cases)),
        "pad": 151643,
        "settings": {**old["settings"], "max_new_tokens": prior.LONG},
    }


def generate(model, tok, inputs, limit):
    return prior.capture(
        tok, style.generate_ids(model, tok, inputs, limit), prior.stop_ids(model), limit
    )


def record(out, number, key, produce, resume):
    path = out / f"call-{number:02d}.json"
    if resume and path.exists():
        part = read(path)
        if part["key"] != key or part["digest"] != fingerprint(part["rows"]):
            raise ValueError(f"Changed input or damaged generation {number}.")
        return part["rows"]
    rows = produce()
    publish(path, {"key": key, "rows": rows, "digest": fingerprint(rows)})
    return rows


def run(host, source, edit, out, resume=False):
    if (
        (out.exists() and not resume)
        or (out / "run.json").exists()
        or any(out.resolve().is_relative_to(p.resolve()) for p in (source, edit))
    ):
        raise ValueError(
            "Choose a new results directory outside the inputs or resume an incomplete run."
        )
    meta = identity(host)

    def verify():
        if (
            adapter.fingerprint(source) != meta["model"]
            or adapter.fingerprint(edit) != meta["adapter"]
        ):
            raise ValueError("Use the registered checkpoint and practice adapter.")
        adapter.verify(edit, meta["model"])

    verify()
    cfg = Compute("cpu" if host == "cpu" else "cuda", "bfloat16", 12, 6)
    model, tok, settings = style.setup(source, cfg)
    import peft
    import torch

    if (
        {**settings, "max_new_tokens": prior.LONG} != meta["settings"]
        or tok.pad_token_id != meta["pad"]
        or prior.stop_ids(model) != meta["eos"]
        or peft.__version__ != meta["peft"]
        or host == "gpu"
        and torch.cuda.get_device_name() != meta["gpu"]
    ):
        raise ValueError("The registered runtime changed.")
    plans = registered(tok, model.device)
    data = execute(model, tok, edit, out, meta, plans, resume)
    verify()
    publish(out / "run.json", data)
    print("Saved", out / "run.json", flush=True)


def execute(model, tok, edit, out, meta, plans, resume):
    """Checkpoint completed generations and store identical replies only once."""
    if resume:
        if (out / "run.json").exists() or not (out / "manifest.json").is_file():
            raise ValueError("Resume requires an incomplete run with its manifest.")
        if read(out / "manifest.json") != meta:
            raise ValueError("The saved run uses different inputs.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(out / "manifest.json", meta)
    sides = prior.SIDES if edit else ("original",)
    count = sum(len(entries) for _, entries in plans) * len(sides)
    if resume:
        saved = list(out.glob("call-*.json"))
        if len(saved) > count or {f.name for f in saved} != {
            f"call-{i + 1:02d}.json" for i in range(len(saved))
        }:
            raise ValueError("Unexpected or missing saved generation.")
    limit = meta["settings"]["max_new_tokens"]
    wrapped = adapter.attach(model, edit) if edit else model
    groups = []
    answers = []
    seen = {}

    def index(row):
        digest = fingerprint(row)
        if digest not in seen:
            seen[digest] = len(answers)
            answers.append(row)
        return seen[digest]

    n = 0
    try:
        for i, (layout, entries) in enumerate(plans, 1):
            trials = []
            for name, inputs in entries:
                inputs_id = stamp(name, inputs)
                trial = inputs_id.copy()
                for side in sides:
                    n += 1
                    key = fingerprint([meta, i, inputs_id, side])
                    with (
                        wrapped.disable_adapter()
                        if edit and side == "original"
                        else nullcontext()
                    ):
                        rows = record(
                            out,
                            n,
                            key,
                            lambda inputs=inputs: generate(wrapped, tok, inputs, limit),
                            resume,
                        )
                    if not layout or any(
                        len(rows) != len(ids) for ids in layout.values()
                    ):
                        raise ValueError("Incomplete batch.")
                    trial[side] = [index(row) for row in rows]
                    print(f"{n}/{count} batch {i} {name} {side}", flush=True)
                trials.append(trial)
            groups.append({**layout, "trials": trials})
    finally:
        if edit:
            wrapped.unload()
    return {**meta, "groups": groups, "answers": answers}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=["cpu", "gpu"])
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    run(args.host, args.model, args.adapter, args.out, args.resume)
