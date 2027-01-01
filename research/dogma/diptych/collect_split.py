# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered Diptych interventions locally. Never merge into the base."""

import argparse
import gc
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import diptych as d
import split_adapter as split
from diptych import HERE, check, imp, job

collect = job.collect


def freeze(folder, parent):
    """Pin all new inputs and both component files before opening any checkpoint."""
    collect.prepare(12)
    from transformers import AutoTokenizer

    check(d.sha(imp.read("pins.json")) == d.PINS, "Different Imprimatur pins")
    old, items, inputs = job.fixed()
    check(job.current() == old["versions"], "Different runtime")
    ref = old["models"]["q27"]
    for name, value in ref["files"].items():
        if not name.endswith(".safetensors"):
            check(collect.sha(folder / name) == value, "Changed model input " + name)
    check(ref["adapter"] == split.PARENT, "Different parent")
    parts = split.split(split.read(parent))
    labels = {k: split.hashes(v) for k, v in parts.items()}
    joined = split.join(parts)
    check(split.hashes(joined) == ref["adapter"], "Round trip")
    qs = items + d.fresh()
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    codes, ids = collect.encode(tok, qs, False)
    check(ids[:162] == inputs["q27"] and codes == ref["codes"], "Changed tokens")
    check(
        [imp.public(x) for x in items] == [imp.public(x) for x in d.prior()], "Base set"
    )
    data = {"questions.jsonl": d.encode(qs), "inputs.json": d.encode([ids])}
    source = {
        f: collect.sha(HERE / f)
        for f in ("diptych.py", "split_adapter.py", "collect_split.py", "PLAN.md")
    }
    source.update(
        {
            f: d.sha(imp.read(f))
            for f in (
                "imprimatur.py",
                "collect_press.py",
                "check_press.py",
                "score_press.py",
            )
        }
    )
    source.update({f: old["source"][f] for f in job.SHARED})
    source.update({k: d.sha(b) for k, b in data.items()})
    protocol = {
        "source": source,
        "model": ref,
        "parts": labels,
        "versions": job.current(),
        "original": d.SOURCE,
        "schedule": d.JOBS,
        "threads": 12,
        "limit": imp.c.LIMIT,
    }
    data["protocol.json"] = d.encode([protocol])
    for name, b in data.items():
        dest = HERE / name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(b)
        check(dest.read_bytes() == b, "Changed " + name)
    d.fixed()
    print(len(qs), "prompts,", len(d.JOBS), "batches,", 18 * len(d.JOBS), "generations")


def check_live(model, adapter):
    """Read the actual PEFT factors back from memory, including any dtype conversion."""
    import torch
    from safetensors.torch import load_file

    weights = load_file(adapter / split.WEIGHTS)
    seen = set()
    for name, layer in model.named_modules():
        if not hasattr(layer, "lora_A"):
            continue
        check(
            layer.scaling == {"default": 1.0} and layer.active_adapters == ["default"],
            "Scaling or routing " + name,
        )
        for side in "AB":
            key = f"{name}.lora_{side}.weight"
            block = getattr(layer, "lora_" + side)
            check(
                set(block.keys()) == {"default"} and key in weights,
                "Unexpected site " + key,
            )
            w = block["default"].weight.detach()
            check(
                torch.equal(w, weights[key].to(w.dtype)), "Changed live factor " + key
            )
            seen.add(key)
    check(seen == set(weights), "Missing sites")
    print(adapter.name, len(seen) // 2, "active sites verified")


def process(folder, adapter, group, ref, qs, ids, out):
    pending = []
    for arm, key in group:
        path = out / f"{arm}-{key}.json"
        if path.exists():
            d.saved(out, arm, key, qs[key], ids[key])
            print("Verified saved", path.name)
        else:
            pending.append((arm, key, path))
    if not pending:
        return
    loaded = job.load("q27", folder, adapter, ref)
    model, _, tok, _, _ = loaded
    check_live(model, adapter)
    for arm, key, path in pending:
        codes, input_ids = collect.encode(tok, qs[key], False)
        check(codes == ref["codes"] and input_ids == ids[key], "Changed input")
        enabled = arm not in ("base", "before", "after")
        start = monotonic()
        with nullcontext() if enabled else model.disable_adapter():
            s = model.get_model_status()
            check(
                s.enabled is enabled
                and s.active_adapters == ["default"]
                and not s.merged_adapters,
                "Adapter status",
            )
            rows = list(collect.batch(loaded, qs[key]))
        job.verify(rows, qs[key], ids[key])
        with path.open("xb") as f:
            f.write(d.encode([d.ticket(arm, key, rows)]))
        check(d.saved(out, arm, key, qs[key], ids[key]) == rows, "Write did not verify")
        if arm in d.CONTROLS:
            source = "edit" if d.CONTROLS[arm] == "full" else "base"
            expected = [
                d.raw(p, source) for p in d.prior() if p["id"].startswith(key + "/")
            ]
            print(
                "Control",
                arm,
                sum(a == b for a, b in zip(rows, expected, strict=True)),
                "of 18 exact",
            )
        print(
            path.name, len(rows), round(monotonic() - start, 1), "seconds", flush=True
        )


def run(folder, adapters, out):
    collect.prepare(12)
    protocol, qs, ids = d.fixed()
    check(job.current() == protocol["versions"], "Changed runtime")
    ref = protocol["model"]
    check(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (folder, adapters)
        ),
        "Choose an output outside weights and adapters",
    )
    parts = {k: split.read(adapters / k) for k in d.PARTS}
    check(
        {k: split.hashes(v) for k, v in parts.items()} == protocol["parts"],
        "Changed components",
    )
    joined = split.join(parts)
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in ref["files"] if k.endswith(".safetensors")},
        "Unexpected shards",
    )
    check(
        all(collect.sha(folder / f) == h for f, h in ref["files"].items()),
        "Changed weights",
    )
    print("Verified local model, parent, parts and runtime")
    out.mkdir(exist_ok=True, parents=True)
    full = out / "joined"
    if not full.exists():
        split.write(full, joined)
    check(split.read(full) == joined, "Reconstruction differs")
    for mode, group in d.GROUPS.items():
        process(
            folder,
            full if mode == "joined" else adapters / mode,
            group,
            ref,
            qs,
            ids,
            out,
        )
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("freeze")
    reg.add_argument("folder", type=Path)
    reg.add_argument("parent", type=Path)
    panel = sub.add_parser("run")
    for opt in ("folder", "adapters", "out"):
        panel.add_argument(opt, type=Path)
    a = cli.parse_args()
    if a.action == "freeze":
        freeze(a.folder, a.parent)
    else:
        run(a.folder, a.adapters, a.out)
