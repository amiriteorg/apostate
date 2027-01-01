# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try a short prompt in all four conditions. Use one local checkpoint at a time."""

import gc
import json
import tempfile
from pathlib import Path

import collect_split as run
import diptych as d
import split_adapter as split
from diptych import check, job


def generate(folder, adapter, question, ref, original):
    loaded = job.load("q27", folder, adapter, ref)
    model, _, tok, _, _ = loaded
    run.check_live(model, adapter)
    codes, ids = job.collect.encode(tok, [question], False)
    check(
        codes == ref["codes"] and 0 < len(ids[0]) <= 2048,
        "Use a prompt of up to 2,048 tokens including the template",
    )
    if original:
        with model.disable_adapter():
            check(
                model.get_model_status().enabled is False, "Expected the original model"
            )
            yield "base", next(job.collect.batch(loaded, [question]))
    status = model.get_model_status()
    check(
        status.enabled is True
        and status.active_adapters == ["default"]
        and not status.merged_adapters,
        "Expected one active adapter",
    )
    yield adapter.name, next(job.collect.batch(loaded, [question]))


def ask(folder, parts, prompt):
    check(prompt.strip(), "Enter a short question")
    ref = json.loads(d.read("protocol.json"))["model"]
    components = {k: split.read(parts / k) for k in split.PARTS}
    full = split.join(components)
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in ref["files"] if k.endswith(".safetensors")},
        "Expected the pinned local Qwen3.8 27B shards",
    )
    print("Checking the base checkpoint and two adapters…", flush=True)
    job.collect.prepare(12)
    check(
        all(job.collect.sha(folder / f) == h for f, h in ref["files"].items()),
        "Different model files",
    )
    q = {"id": "local", "prompt": prompt}
    signatures = set()
    with tempfile.TemporaryDirectory() as root:
        whole = Path(root) / "full"
        split.write(whole, full)
        for k in (*d.PARTS, "full"):
            adapter = whole if k == "full" else parts / k
            for name, r in generate(folder, adapter, q, ref, k == "attention"):
                signatures.add(tuple(r[f] for f in d.POSITION))
                check(len(signatures) == 1, "Input changed between runs")
                end = " [16-token limit]" if r["finish"] == "length" else ""
                print(f"{name:10} {r['text']!r}{end}", flush=True)
            gc.collect()
