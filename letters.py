# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the same yes/no questions with the letter assignment and option order crossed."""

import argparse
from pathlib import Path

import adapter
import opinion_study
import order_study as edit
import reversal
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read

HERE = edit.HERE.parent / "letters"
FORMAT = "apostate-letters/1"
LIMIT = edit.LIMIT
SIZE = 24
ORDERS = ("yn", "ny")
CODES = ("a", "b", "plain")
ARMS = ("original", "plain", "project", "restored")


def label(meaning, code):
    if code == "plain":
        return meaning
    if code not in ("a", "b") or meaning not in ("yes", "no"):
        raise ValueError("Expected yes or no and a registered assignment.")
    return "A" if (meaning == "yes") == (code == "a") else "B"


def ask(question, code, order):
    """No answer or metadata enters a model call."""
    x, y = {"yn": ("yes", "no"), "ny": ("no", "yes")}[order]
    if code == "plain":
        return f"{question} Reply with only {x} or {y}. Do not explain."
    return (
        f"{question} Use {label(x, code)} for {x} and {label(y, code)} for {y}. "
        "Reply with only the letter. Do not explain."
    )


def questions():
    data = read(HERE / "cases.json")
    words = data["words"]
    out = {}
    for i, topic in enumerate(data["topics"]):
        j = 1 + (i // 2) % 2
        for state in edit.STATES:
            row = reversal.record(i, topic, state, data["people"])
            prompts = reversal.prompts(row, "alias")
            for word in reversal.WORDS:
                p = prompts[f"{word}{j}yn"].split(" Reply with only ")[0]
                key = "yes" if (word == "this") == (state == "present") else "no"
                out.setdefault(
                    word + str(1 + (i + (state == "missing")) % 2), []
                ).append((p, key))
        a, b = i + 31, 5 + i % 4
        out.setdefault("sum", []).append(
            (
                f"Is {a} plus {b} equal to {a + b + i % 2}?",
                "yes" if i % 2 == 0 else "no",
            )
        )
        x, y = words[i], words[i if i % 2 else (i + 5) % SIZE]
        out.setdefault("word", []).append(
            (
                f'Is the word "{x}" identical to the word "{y}"?',
                "yes" if x == y else "no",
            )
        )
    return out


def groups():
    return {
        f"{probe}-{code}-{order}": [
            (ask(q, code, order), label(key, code)) for q, key in rows
        ]
        for probe, rows in questions().items()
        for code in CODES
        for order in ORDERS
    }


def columns(arm):
    return [k for k in groups() if ("-plain-" in k) == (arm == "plain")]


def plan(tok, device):
    return edit.plan(tok, device, {k: [q for q, _ in v] for k, v in groups().items()})


def run(key, folder, out, device, *, resume=False):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Choose a fresh output folder or resume an interrupted run.")
    pins = read(HERE / "inputs.json")
    base = adapter.fingerprint(folder)
    path = edit.HERE / f"{key}.safetensors"
    digest = adapter.digest(path)
    if pins["questions"] != fingerprint(groups()) or (base, digest) != (
        pins[key]["model"],
        pins[key]["edit"],
    ):
        raise ValueError("Wrong prompts, checkpoint or edit.")
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", SIZE, 8))
    inputs = plan(tok, model.device)
    ids = {col: opinion_study.unpad(x) for col, x in inputs.items()}
    if fingerprint(ids) != pins[key]["tokens"]:
        raise ValueError("Changed chat template or input IDs.")
    pair = tuple(
        t.to(model.device) for t in edit.load(path, base, model.config.hidden_size)
    )
    meta = {
        "format": FORMAT,
        "checkpoint": key,
        "model": base,
        "system": SYSTEM,
        "questions": pins["questions"],
        "tokens": pins[key]["tokens"],
        "edit": digest,
        "settings": {**settings, "max_new_tokens": LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    manifest = out / "manifest.json"
    if resume:
        if read(manifest) != meta:
            raise ValueError("Different run settings.")
    else:
        out.mkdir(mode=0o700, parents=True)
        publish(manifest, meta)
    runs = {}
    n = 0
    count = sum(len(columns(a)) for a in ARMS)
    files = list(out.glob("call-*.json"))
    if len(files) > count or {p.name for p in files} != {
        f"call-{i + 1:02d}.json" for i in range(len(files))
    }:
        raise ValueError("Missing or unexpected saved call.")
    for arm in ARMS:
        runs[arm] = {}
        for col in columns(arm):
            n += 1

            def generate(arm=arm, batch=inputs[col]):
                with edit.install(
                    model.get_output_embeddings(),
                    pair,
                    "project" if arm == "project" else "original",
                ):
                    return opinion_study.generate(model, tok, batch, LIMIT)

            replies = opinion_study.record(
                out, n, fingerprint([meta, arm, col]), generate, resume
            )
            if len(replies) != SIZE:
                raise ValueError("Incomplete batch.")
            runs[arm][col] = replies
            print(f"{n}/{count}", arm, col, flush=True)
    if base != adapter.fingerprint(folder):
        raise ValueError("Checkpoint changed during the study.")
    publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=("q4", "smol"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(args.checkpoint, args.model, args.out, args.device, resume=args.resume)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
