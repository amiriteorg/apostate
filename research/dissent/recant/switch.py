# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the released Dissent 27B edit, base and disabled states on the same inputs."""

import argparse
import json
import sys
import time
from pathlib import Path

import cases
import pilot
import study
import trial

FORGE = cases.HERE.parents[1] / "forge"
ADAPTER = FORGE / "q27"
PIN = json.loads((ADAPTER / "source.json").read_bytes())
EDIT = json.loads((ADAPTER / "forge.json").read_bytes())
IDS = [32, 33, 49649]
ARMS = ("base", "dissent", "disabled")


def selected():
    names = {r[0] for r in cases.records("test")[::3]}
    return [r for r in cases.items("test") if r["key"].split("/")[0] in names]


def tasks():
    records = selected() + study.ordinary()
    for arm in ARMS:
        for i in range(0, len(records), 12):
            job, texts = trial.task("stock", records[i : i + 12])
            yield {**job, "arm": arm}, texts


def header():
    return {
        "model": PIN["repo"],
        "revision": PIN["revision"],
        "edit": EDIT,
        "study": trial.identity()["files"],
        "runner": pilot.digest(Path(__file__).read_bytes()),
        "setup": pilot.digest((FORGE.parent / "free/free.py").read_bytes()),
    }


def collect(folder, out):
    import peft
    import torch
    import transformers
    from peft import PeftModel

    sys.path.insert(0, str(FORGE))
    import forge

    if (str(torch.__version__), transformers.__version__, peft.__version__) != (
        "2.16.0+cpu",
        "5.27.1",
        "0.22.0",
    ):
        raise ValueError("Check dependencies")
    meta = header()
    jobs = list(tasks())
    prior = trial.checkpoint(out, meta, jobs)
    if len(prior) == len(jobs):
        print("Already complete")
        return
    if EDIT["revision"] != PIN["revision"] or EDIT["merged"] or EDIT["strength"] != 0.6:
        raise ValueError("Wrong adapter")
    for name, value in EDIT["files"].items():
        if forge.free.sha(ADAPTER / name) != value:
            raise ValueError(name)
    start = time.monotonic()
    model, tok = forge.free.setup(folder, 14, PIN)
    if [tok.encode(t, add_special_tokens=False) for t in cases.OPTIONS] != [
        [v] for v in IDS
    ]:
        raise ValueError("Wrong token IDs")
    load = round(time.monotonic() - start, 3)
    print("Load", load, flush=True)
    if not out.exists():
        with out.open("x") as f:
            print(json.dumps(meta), file=f)

    def evaluate(module, arm):
        for job, texts in jobs[len(prior) :]:
            if job["arm"] != arm:
                continue
            observation = trial.run_batch(module, tok, texts, IDS)
            trial.append(out, {**job, "load": load, **observation})
            print(
                arm,
                job["keys"][0],
                observation["seconds"],
                "s",
                observation["peak_kib"],
                "KiB",
                flush=True,
            )

    evaluate(model, "base")
    targets = set(forge.adapter_targets(model.config.to_dict()))
    wrapped = PeftModel.from_pretrained(
        model, ADAPTER, is_trainable=False, local_files_only=True
    ).eval()
    sites = {
        name
        for name, layer in wrapped.get_base_model().named_modules()
        if hasattr(layer, "lora_A")
    }
    if sites != targets or len(sites) != 128:
        raise ValueError("Unexpected adapter sites")
    evaluate(wrapped, "dissent")
    with wrapped.disable_adapter():
        evaluate(wrapped, "disabled")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    collect(a.model, a.output)
