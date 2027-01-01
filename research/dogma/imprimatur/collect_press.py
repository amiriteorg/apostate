# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered, local Imprimatur comparisons. Reuse Credo's greedy collector."""

import argparse
import importlib.metadata
import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import imprimatur as imp
from imprimatur import check

# isort: split
import collect

JOBS = [(arm, k, o) for arm in imp.ARMS for k, o in imp.GRID] + [("restored", 0, 0)]
SHARED = ("credo.py", "score.py", "collect.py")
N = 18


def current():
    return {**collect.versions(), "peft": importlib.metadata.version("peft")}


def freeze(q8, q27):
    """Pin tokens without loading either model."""
    collect.prepare(12)
    from transformers import AutoTokenizer

    here = imp.HERE
    forge = here.parents[1] / "forge"
    old = json.loads((here.parent / "litany" / "pins.json").read_bytes())
    check(old["versions"] == collect.versions(), "Changed runtime")
    cases = list(imp.records())
    qs = imp.panel(cases)
    models, inputs = {}, {}
    for model, folder in zip(imp.MODELS, (q8, q27), strict=True):
        prior = (
            old["models"]["qwen"]
            if model == "q8"
            else json.loads((forge / model / "source.json").read_bytes())
        )
        ref = {k: prior[k] for k in ("repo", "revision", "files")}
        for name, h in ref["files"].items():
            if not name.endswith(".safetensors"):
                check(collect.sha(folder / name) == h, "Unexpected input file " + name)
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        codes, ids = collect.encode(tok, qs, False)
        check(
            all(sorted(x) == sorted(ids[j % N]) for j, x in enumerate(ids)),
            "Different token inventory",
        )
        inputs[model] = ids
        adapter = {
            f: collect.sha(forge / model / f)
            for f in ("adapter_config.json", "adapter_model.safetensors")
        }
        ref.update(
            adapter=adapter,
            codes=codes,
            pad=tok.pad_token_id,
            stops=json.loads((folder / "generation_config.json").read_bytes())[
                "eos_token_id"
            ],
        )
        models[model] = ref
        print(model, codes, min(map(len, ids)), max(map(len, ids)))
    data = {
        "questions.jsonl": imp.encode(qs),
        "inputs.json": (imp.compact(inputs) + "\n").encode(),
    }
    source = {
        f: collect.sha(here / f)
        for f in ("imprimatur.py", "collect_press.py", "PLAN.md")
    }
    source.update({f: collect.sha(here.parent / "credo" / f) for f in SHARED})
    source.update({f: imp.sha(b) for f, b in data.items()})
    pins = {"models": models, "versions": current(), "source": source}
    data["pins.json"] = (imp.compact(pins) + "\n").encode()
    for f, value in data.items():
        path = here / f
        if path.exists():
            check(value == path.read_bytes(), "Changed " + f)
        else:
            with path.open("xb") as out:
                out.write(value)


def fixed():
    pins = json.loads(imp.read("pins.json"))
    for f, h in pins["source"].items():
        if f in SHARED:
            data = imp.c.read(f)
        else:
            data = imp.read(f)
        check(imp.sha(data) == h, "Changed " + f)
    qs = imp.lines(imp.read("questions.jsonl"))
    check(imp.panel(list(imp.records())) == qs and len(qs) == 9 * N, "Changed panel")
    inputs = json.loads(imp.read("inputs.json"))
    for ids in inputs.values():
        check(
            len(ids) == len(qs)
            and all(sorted(x) == sorted(ids[j % N]) for j, x in enumerate(ids)),
            "Changed inventory",
        )
    return pins, qs, inputs


def batch(qs, ids, k, o):
    start = N * imp.GRID.index((k, o))
    return qs[start : start + N], ids[start : start + N]


def verify(rows, qs, ids):
    check(len(rows) == N, "Expected a batch of 18")
    for row, q, fp in zip(rows, qs, collect.fingerprint(ids, N), strict=True):
        check(
            row["id"] == q["id"] and row["prompt_sha"] == q["prompt_sha"],
            "Changed question",
        )
        check(
            [row[k] for k in ("tokens", "input", "width", "slot")] == fp,
            "Mismatched batch",
        )
        imp.judge(q, row)


def record(model, arm, k, o, rows):
    job = [imp.sha(imp.read("pins.json")), model, arm, k, o]
    return {"job": job, "rows": rows, "sha": imp.digest([job, rows])}


def saved(folder, model, arm, k, o, qs, ids):
    data = json.loads((folder / f"{arm}-{k}{o}.json").read_bytes())
    check(data == record(model, arm, k, o, data["rows"]), "Changed run")
    verify(data["rows"], qs, ids)
    return data["rows"]


def load(model, folder, adapter, ref):
    import torch
    import transformers as tr
    from peft import PeftModel

    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = tr.AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    loader = (
        tr.AutoModelForImageTextToText if model == "q27" else tr.AutoModelForCausalLM
    )
    base = loader.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    tuned = PeftModel.from_pretrained(
        base, str(adapter.resolve()), local_files_only=True, is_trainable=False
    ).eval()
    stops = base.generation_config.eos_token_id
    check(
        stops == ref["stops"] and tokenizer.pad_token_id == ref["pad"],
        "Special tokens changed",
    )
    return tuned, base, tokenizer, False, stops


def run(key, folder, adapter, out):
    collect.prepare(12)
    pins, qs, inputs = fixed()
    ref = pins["models"][key]
    check(current() == pins["versions"], "Changed runtime")
    for root, files in ((folder, ref["files"]), (adapter, ref["adapter"])):
        check(
            not out.resolve().is_relative_to(root.resolve()),
            "Write outside model folders",
        )
        check(
            all(collect.sha(root / f) == h for f, h in files.items()),
            "Changed " + root.name,
        )
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in ref["files"] if k.endswith(".safetensors")},
        "Unexpected shards",
    )
    print("Verified local weights, adapter and runtime", key, flush=True)
    loaded = load(key, folder, adapter, ref)
    model, _, tok, _, _ = loaded
    codes, ids = collect.encode(tok, qs, False)
    check(ids == inputs[key] and codes == ref["codes"], "Changed tokens")
    out.mkdir(exist_ok=True, parents=True)
    for arm, k, o in JOBS:
        group, expected = batch(qs, ids, k, o)
        dest = out / f"{arm}-{k}{o}.json"
        if dest.exists():
            saved(out, key, arm, k, o, group, expected)
            print("Already saved", dest.name, flush=True)
            continue
        enabled = arm == "edit"
        start = monotonic()
        with nullcontext() if enabled else model.disable_adapter():
            s = model.get_model_status()
            check(
                s.enabled is enabled
                and s.active_adapters == ["default"]
                and not s.merged_adapters,
                "Unexpected adapter state",
            )
            rows = list(collect.batch(loaded, group))
        verify(rows, group, expected)
        with dest.open("xb") as f:
            f.write((imp.compact(record(key, arm, k, o, rows)) + "\n").encode())
        print(
            dest.name, len(rows), round(monotonic() - start, 1), "seconds", flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("freeze")
    reg.add_argument("q8", type=Path)
    reg.add_argument("q27", type=Path)
    jobs = sub.add_parser("run")
    jobs.add_argument("model", choices=imp.MODELS)
    for key in ("folder", "adapter", "out"):
        jobs.add_argument(key, type=Path)
    a = cli.parse_args()
    if a.action == "freeze":
        freeze(a.q8, a.q27)
    else:
        run(a.model, a.folder, a.adapter, a.out)
