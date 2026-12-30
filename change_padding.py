# SPDX-License-Identifier: AGPL-3.0-or-later
"""After the single-question replay, vary only masked input width on three selected prompts."""

import argparse
from pathlib import Path

import alone
import change_study as study
from rerank import fingerprint, read

TARGETS = ((6, "both"), (9, "b"), (18, "both"))


def run(host, model_path, edit, out):
    import peft
    import torch

    meta = study.identity(host)
    del meta["control"]
    meta["format"] = "apostate-change-padding/1"
    cases = study.examples()
    prompts = [study.question(cases[n - 1], arm) for n, arm in TARGETS]
    meta["questions"] = fingerprint(prompts)
    meta["settings"]["batch_size"] = 1

    def check():
        study.adapter.verify(edit, meta["model"])
        if (
            study.adapter.fingerprint(model_path) != meta["model"]
            or study.adapter.fingerprint(edit) != meta["adapter"]
        ):
            raise ValueError("Use the original checkpoint and practice adapter.")

    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (model_path, edit)
    ):
        raise ValueError("Choose a new output directory outside both inputs.")
    check()
    cfg = study.Compute("cpu" if host == "cpu" else "cuda", "bfloat16", 1, 6)
    model, tok, settings = study.style.setup(model_path, cfg)
    if (
        {**settings, "max_new_tokens": study.LIMIT} != meta["settings"]
        or peft.__version__ != meta["peft"]
        or tok.pad_token_id != meta["pad"]
        or study.runner.prior.stop_ids(model) != meta["eos"]
        or host == "gpu"
        and torch.cuda.get_device_name() != meta["gpu"]
    ):
        raise ValueError("The study runtime changed.")
    grid, _ = study.plan(tok, model.device, study.questions(cases))
    if study.pins(grid) != read(study.HERE / "inputs.json")["4b"][0]:
        raise ValueError("Changed inputs.")
    calls = []
    for (n, arm), q in zip(TARGETS, prompts, strict=True):
        batch = next(study.batches(tok, model.device, study.SYSTEM, [q], 1))
        width = max(map(len, grid[arm]))
        if (
            study.runner.unpad(batch) != [grid[arm][n - 1]]
            or batch.input_ids.shape[1] >= width
        ):
            raise ValueError("Expected the same unpadded row and a wider batch.")
        padded = type(batch)({k: v.clone() for k, v in batch.items()})
        alone.pad_left(padded, tok, width - batch.input_ids.shape[1])
        for x in (batch, padded):
            calls.append((f"{n}-{arm}-{x.input_ids.shape[1]}", x))
    runs = study.execute(model, tok, edit, out, meta, calls, False)
    check()
    study.publish(out / "run.json", {**meta, "runs": runs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=("cpu", "gpu"))
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.host, args.model, args.adapter, args.out)
