# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen 27B comparison on a local checkpoint."""

import argparse
import json
import time
from pathlib import Path

from forge import DISSENT, free, generate

DATA = DISSENT
PIN = json.loads((DATA / "source.json").read_bytes())
QUESTIONS = DATA / "questions.json"
TRIAL = json.loads(QUESTIONS.read_bytes())
ARMS = ("base", "instruction", "zero", "random", "adapter", "restored")


def evaluate(model, tok, arm, out):
    path = out / (arm + ".json")
    if path.exists():
        raise FileExistsError(path)
    prompts = [r["prompt"] for r in TRIAL["cases"]]
    if arm == "instruction":
        prompts = [TRIAL["guide"] + "\n\n" + q for q in prompts]
    rows = []
    for i in range(0, len(prompts), 8):
        start = time.monotonic()
        rows.extend(generate(model, tok, prompts[i : i + 8], 12))
        print(arm, len(rows), round(time.monotonic() - start, 1), "seconds", flush=True)
    data = {
        "arm": arm,
        "revision": PIN["revision"],
        "questions": free.sha(QUESTIONS),
        "rows": rows,
    }
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def adapted(model, tok, folder, out):
    import torch
    from peft import PeftModel

    from forge import adapter_targets

    receipt = json.loads((folder / "forge.json").read_bytes())
    if (
        receipt["revision"] != PIN["revision"]
        or receipt["strength"] != 0.6
        or receipt["merged"]
    ):
        raise ValueError("Check adapter receipt.")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if free.sha(folder / name) != receipt["files"][name]:
            raise ValueError("Adapter checksum mismatch.")
    expected = set(adapter_targets(model.config.to_dict()))
    wrapped = PeftModel.from_pretrained(
        model, folder, is_trainable=False, local_files_only=True
    ).eval()
    actual = {
        name.removeprefix("base_model.model.")
        for name, layer in wrapped.named_modules()
        if hasattr(layer, "lora_A")
    }
    if actual != expected or len(actual) != 128:
        raise ValueError("Adapter did not attach to exactly the planned text modules.")
    evaluate(wrapped, tok, "adapter", out)
    with wrapped.disable_adapter():
        evaluate(wrapped, tok, "restored", out)
    with torch.no_grad():
        for layer in wrapped.modules():
            if hasattr(layer, "lora_B"):
                layer.lora_B["default"].weight.zero_()
    evaluate(wrapped, tok, "zero", out)
    noise = torch.randn(5120, generator=torch.Generator().manual_seed(70))
    with torch.no_grad():
        free.project(wrapped, noise / noise.norm(), 0.6)
    evaluate(wrapped, tok, "random", out)


def run(base, out, threads, adapter=None):
    if (
        threads < 1
        or out.resolve().is_relative_to(base.resolve())
        or (adapter and out.resolve().is_relative_to(adapter.resolve()))
    ):
        raise ValueError("Choose positive threads and an output outside the weights.")
    out.mkdir()
    model, tok = free.setup(base, threads, PIN)
    if adapter:
        adapted(model, tok, adapter, out)
    else:
        for arm in ARMS[:2]:
            evaluate(model, tok, arm, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=15)
    p.add_argument(
        "--adapter",
        type=Path,
        help="Run the four adapter arms instead of the two original arms.",
    )
    a = p.parse_args()
    run(a.base, a.out, a.threads, a.adapter)
