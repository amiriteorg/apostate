# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a registered short-answer study, pinning every prompt and checkpoint."""

import argparse
from pathlib import Path

import adapter
import resolve_study
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read


def run(study, key, folder, out, device, *, resume=False):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Use a new folder or resume an interrupted run.")
    pins = read(study.HERE / "inputs.json")
    questions = study.groups()
    base = adapter.fingerprint(folder)
    if base != pins[key]["model"] or fingerprint(questions) != pins["questions"]:
        raise ValueError("Use the registered checkpoint and prompts.")
    if key == "smol" and device != "cpu":
        raise ValueError("The registered SmolLM2 run uses the CPU.")
    model, tok, settings = style.setup(
        folder, Compute(device, "bfloat16", study.SIZE, 8)
    )
    meta = {
        "format": study.FORMAT,
        "host": "small" if key == "smol" else ("gpu" if device == "cuda" else "cpu"),
        "checkpoint": key,
        "model": base,
        "system": SYSTEM,
        "questions": pins["questions"],
        "tokens": pins[key]["tokens"],
        "modes": ["batch"],
        "settings": {**settings, "max_new_tokens": study.LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    result = resolve_study.execute(
        model, tok, questions, meta, out, resume, study=study
    )
    if (
        fingerprint(result.pop("inputs")) != meta["tokens"]
        or adapter.fingerprint(folder) != base
    ):
        raise ValueError("Input tokens or checkpoint have changed.")
    publish(out / "run.json", result)


def main(study):
    p = argparse.ArgumentParser(description=study.__doc__)
    p.add_argument("checkpoint", choices=("q4", "smol"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(
            study,
            args.checkpoint,
            args.model,
            args.out,
            args.device,
            resume=args.resume,
        )
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
