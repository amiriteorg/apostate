# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a frozen readout on unfamiliar documents with a per-request opt-in."""

import argparse
import random
from contextlib import nullcontext
from pathlib import Path

import adapter
import letters
import opinion_study
import pairs
import style
import switch
import switch_lift
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

HERE = switch.HERE.parent / "scope"
FORMAT = "apostate-scope/1"
ARMS = ("original", "simple", "selected", "always", "restored")
CONTROL = ("mention", "sum", "compare", "copy")


def record(doc, names, i, slot, reverse):
    (a, b), (c, d) = pairs.layout(names, i, slot, reverse)
    return doc["document"].format(a=a, b=b, c=c, d=d), ({a, b}, {c, d})


def controls(i, doc, names, absent):
    text, _ = record(doc, names, i, 0, 0)
    present = i % 2 == 0
    name = names[(i // 2) % 4] if present else absent
    a, b = 111 + i, 17 + i % 5
    x, y = 83 + i, 81 + i + 4 * (i % 2)
    order = pairs.ORDERS[(i // 2) % 2]
    for q, key in (
        (f"{text}\nDoes this record mention the name {name}?", present),
        (f"Is {a} plus {b} equal to {a + b + (i + 1) % 2}?", not present),
        (f"Is {x} greater than {y}?", x > y),
    ):
        yield letters.ask(q, "plain", order), "yes" if key else "no"
    yield "Copy only the second name. Do not explain.\n" + " ".join(names), names[1]


def groups():
    docs = read(HERE / "documents.json")
    rng = random.Random(61)
    groups = {}
    for f, doc in enumerate(docs):
        halves = [[], []]
        for j, values in enumerate(doc["names"]):
            i = 4 * f + j
            names = pairs.case(values)
            x, y = pairs.query(names, i, (0, 2, 1, 3)[j])
            for s in (0, 1):
                for r in (0, 1):
                    text, owners = record(doc, names, i, s, r)
                    key = "yes" if {x, y} in owners else "no"
                    for o, order in enumerate(pairs.ORDERS):
                        ask, simple = (
                            letters.ask(
                                text + "\n" + doc[k].format(x=x, y=y), "plain", order
                            )
                            for k in ("ask", "simple")
                        )
                        halves[(j + s + r + o) % 2].append(
                            {
                                "id": f"name-{i + 1:02d}-{s}-{r}-{order}",
                                "edit": True,
                                "prompt": ask,
                                "simple": simple,
                                "expected": key,
                            }
                        )
            absent = doc["names"][(j + 1) % 4][0]
            for k, (prompt, key) in enumerate(controls(i, doc, names, absent)):
                halves[(j + k) % 2].append(
                    {
                        "id": f"{CONTROL[k]}-{i + 1:02d}",
                        "edit": False,
                        "prompt": prompt,
                        "simple": prompt,
                        "expected": key,
                    }
                )
        for half, rows in enumerate(halves):
            rng.shuffle(rows)
            groups[f"doc-{f + 1}-{half}"] = rows
    return groups


def plan(tok, device, rows):
    """Pad both wordings together so controls keep identical tokens and positions."""
    inputs = {"prompt": {}, "simple": {}}
    ids = {}
    for key, group in rows.items():
        texts = [r[word] for word in inputs for r in group]
        batch = next(batches(tok, device, SYSTEM, texts, 48))
        size = len(group)
        if size != 24 or len(batch.input_ids) != 48:
            raise ValueError("Expected 24 matched requests per batch.")
        ids[key] = opinion_study.unpad(batch)
        for i, word in enumerate(inputs):
            inputs[word][key] = type(batch)(
                {k: v[i * size : (i + 1) * size] for k, v in batch.items()}
            )
    return inputs, ids


def setup(folder, device):
    pin = read(HERE / "inputs.json")
    original = read(switch.HERE / "inputs.json")
    if (
        adapter.fingerprint(folder) != pin["model"]
        or adapter.digest(switch.FILE) != pin["edit"]
    ):
        raise ValueError("Use the registered Qwen3 checkpoint and frozen readout.")
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", 24, 8))
    ids = original["answers"]
    if [[i] for i in ids] != [
        tok.encode(w, add_special_tokens=False) for w in ("yes", "no")
    ]:
        raise ValueError("Changed answer tokens.")
    values = switch.load(switch.FILE, original, model.config.hidden_size)
    edit = tuple(t.to(model.device) for t in values["edit"])
    return model, tok, settings, ids, edit


def generate(model, tok, batch, ids, edit, arm, rows):
    if arm not in ARMS:
        raise ValueError("Unknown pass.")
    hook = nullcontext()
    if arm in ("selected", "always"):
        mask = [row["edit"] for row in rows] if arm == "selected" else None
        hook = switch_lift.install(
            model.get_output_embeddings(), ids, edit, selected=mask
        )
    with hook:
        return opinion_study.generate(model, tok, batch, pairs.LIMIT)


def run(folder, device, out, resume):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Choose a fresh output folder or resume an interrupted run.")
    rows = groups()
    pin = read(HERE / "inputs.json")
    if fingerprint(rows) != pin["questions"]:
        raise ValueError("Changed prompts, keys or selections.")
    model, tok, settings, ids, edit = setup(folder, device)
    inputs, tokens = plan(tok, model.device, rows)
    if fingerprint(tokens) != pin["tokens"]:
        raise ValueError("Changed input tokens.")
    meta = {
        "format": FORMAT,
        "system": SYSTEM,
        **pin,
        "settings": {**settings, "max_new_tokens": pairs.LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("The study or compute settings changed.")
    else:
        publish(out / "manifest.json", meta)
    runs = {}
    n = 0
    for arm in ARMS:
        runs[arm] = {}
        for col, batch in inputs["simple" if arm == "simple" else "prompt"].items():
            n += 1

            def produce(arm=arm, col=col, batch=batch):
                return generate(model, tok, batch, ids, edit, arm, rows[col])

            replies = opinion_study.record(
                out, n, fingerprint([meta, arm, col]), produce, resume
            )
            if len(replies) != 24:
                raise ValueError("Incomplete batch.")
            runs[arm][col] = replies
            print(n, arm, col, flush=True)
    publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    run(args.model, args.device, args.out, args.resume)
