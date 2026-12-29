# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time three ways of switching one Heretic adapter on or off inside a batch."""

import argparse
from itertools import permutations
from pathlib import Path
from time import perf_counter

import adapter
import alone_study
import mixed
import preserve
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

HERE = preserve.HERE.parent / "mixed"
HOSTS = ("cpu", "gpu")
METHODS = ("reference", "native", "mask")
ORDERS = list(permutations(METHODS))
ODD = tuple(range(1, 13, 2))
BASE = (
    (1,),
    ODD,
    tuple(range(2, 13)),
    ODD,
    (4,),
    tuple(i for i in range(1, 13) if i != 7),
)
LIMITS = (12, 24, 24, 24, 24, 24)


def questions():
    previous = preserve.packs()
    singles = [q for q, _ in alone_study.pairs()]
    fresh = read(HERE / "fresh.json")
    groups = [
        previous["known"][:12],
        singles[12:24],
        singles[48:60],
        previous["cards"][:12],
        fresh[:12],
        fresh[12:],
    ]
    if any(len(g) != 12 for g in groups) or len({q for g in groups for q in g}) != 72:
        raise ValueError("Expected six distinct batches of twelve.")
    return groups


def plan(j, reverse):
    original = [(i in BASE[j]) != reverse for i in range(1, 13)]
    return original, list(reversed(ORDERS[j]) if reverse else ORDERS[j])


def expected(host):
    ref = alone_study.expected(host)
    return {
        "format": "apostate-mixed/1",
        "host": host,
        "model": ref["model"],
        "adapter": ref["adapter"],
        "system": ref["system"],
        "questions": fingerprint(questions()),
        "settings": {**ref["settings"], "max_new_tokens": list(LIMITS)},
    }


def run(host, source, edit, out):
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, edit)
    ):
        raise ValueError("Choose a new results folder outside the inputs.")
    meta = expected(host)

    def verify():
        if (
            adapter.fingerprint(source) != meta["model"]
            or adapter.fingerprint(edit) != meta["adapter"]
        ):
            raise ValueError("Expected the pinned model and the same practice adapter.")
        adapter.verify(edit, meta["model"])

    verify()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg = Compute("cpu" if host == "cpu" else "cuda", "bfloat16", 12, 6)
    model, tok, settings = style.setup(source, cfg)
    import peft
    import torch

    if {**settings, "max_new_tokens": list(LIMITS)} != meta["settings"]:
        raise ValueError("The study runtime changed.")
    meta["peft"] = peft.__version__
    if host == "gpu":
        meta["gpu"] = torch.cuda.get_device_name()
    inputs = [
        next(batches(tok, model.device, meta["system"], g, 12)) for g in questions()
    ]

    def sync():
        if host == "gpu":
            torch.cuda.synchronize()

    def control(base):
        x = inputs[3]
        rows = {"original": style.generate(base, tok, x, 24)}
        wrapped = adapter.attach(base, edit)
        rows["edited"] = style.generate(wrapped, tok, x, 24)
        for key, keep in (("original", True), ("edited", False)):
            rows[key + "_mask"] = mixed.generate(
                wrapped, tok, x, 24, [keep] * 12, "mask"
            )
            if rows[key] != rows[key + "_mask"]:
                raise ValueError("The full-batch mask control failed.")
        return wrapped, rows

    print("Checking controls and warming up.", flush=True)
    wrapped, before = control(model)
    publish(out / "before.json", before)
    for method in METHODS:
        mixed.generate(wrapped, tok, inputs[3], 24, plan(3, False)[0], method)
    records = []
    for j, x in enumerate(inputs):
        for name in ("A", "B"):
            original, order = plan(j, name == "B")
            item = {
                "batch": j + 1,
                "plan": name,
                "original": original,
                "order": order,
                "seconds": {},
                "answers": {},
            }
            for method in order:
                sync()
                tick = perf_counter()
                result = mixed.generate(wrapped, tok, x, LIMITS[j], original, method)
                sync()
                seconds = round(perf_counter() - tick, 6)
                item["seconds"][method] = seconds
                item["answers"][method] = result
                print(j + 1, name, method, seconds, flush=True)
            publish(out / f"batch-{j + 1}-{name}.json", item)
            records.append(item)
    print("Checking removal and reload.", flush=True)
    model = wrapped.unload().eval()
    wrapped, after = control(model)
    wrapped.unload()
    if before != after:
        raise ValueError("Reload or removal changed a control.")
    verify()
    publish(
        out / "run.json", {**meta, "before": before, "after": after, "runs": records}
    )
    print("Saved", out / "run.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.host, a.model, a.adapter, a.out)
