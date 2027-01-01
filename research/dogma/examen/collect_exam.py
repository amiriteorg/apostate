# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect Examen on the pinned local Qwen3.8 27B and Diptych adapters."""

import argparse
import gc
import json
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import examen as ex
from examen import HERE, check

if not (HERE / "collect_split.py").is_file() and (HERE.parent / "diptych").is_dir():
    sys.path.insert(0, str(HERE.parent / "diptych"))

import collect_split as run
from collect_split import collect, job, split

THREADS = 8
SCHEDULE = (
    ("mlp", ("base", "mlp")),
    ("attention", ("attention",)),
    ("full", ("full", "off")),
)
JOBS = tuple((a, k) for _, arms in SCHEDULE for a in arms for k in ex.TASKS)
SHARED = (
    "diptych.py",
    "collect_split.py",
    "split_adapter.py",
    "imprimatur.py",
    "collect_press.py",
    *job.SHARED,
)
POSITION = ("tokens", "input", "width", "slot")
OUTPUT = ("ids", "finish", "text", "digits", "top", "log_z")
RAW = ("id", "prompt_sha", *POSITION, *OUTPUT)


def source(name):
    if name in job.SHARED:
        return run.imp.c.read(name)
    if name in ("imprimatur.py", "collect_press.py"):
        return run.imp.read(name)
    if name in SHARED:
        return run.d.read(name)
    return ex.read(name)


def pieces(tok):
    table = [tok.encode(v, add_special_tokens=False) for v in ex.DIGITS]
    check(
        all(len(x) == 1 for x in table) and len({x[0] for x in table}) == 10,
        "Expected single-token digits",
    )
    return [x[0] for x in table]


def verify_parts(path, ref):
    halves = {k: split.read(path / k) for k in split.PARTS}
    check(
        {k: split.hashes(v) for k, v in halves.items()} == ref["parts"],
        "Changed components",
    )
    full = split.join(halves)
    check(split.hashes(full) == ref["model"]["adapter"], "Changed parent")
    return full


def freeze(folder, path):
    collect.prepare(THREADS)
    from transformers import AutoTokenizer

    original = json.loads(run.d.read("protocol.json"))
    info = {k: original[k] for k in ("versions", "model", "parts")}
    verify_parts(path, info)
    check(job.current() == info["versions"], "Changed runtime")
    for f, h in info["model"]["files"].items():
        if not f.endswith(".safetensors"):
            check(collect.sha(folder / f) == h, "Changed config " + f)
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    qs = ex.panel()
    inputs = {q["id"]: collect.tokens(tok, q, False) for q in qs}
    for a, b in zip(qs[::2], qs[1::2], strict=True):
        check(
            sum(m != n for m, n in zip(inputs[a["id"]], inputs[b["id"]], strict=True))
            == 1,
            "Pair must change one input token",
        )
    data = {"questions.jsonl": ex.encode(qs), "inputs.json": ex.encode([inputs])}
    files = {
        f: ex.sha(source(f))
        for f in (*SHARED, "PLAN.md", "examen.py", "collect_exam.py")
    }
    files.update({k: ex.sha(v) for k, v in data.items()})
    info.update(
        files=files,
        digits=pieces(tok),
        seed=ex.SEED,
        threads=THREADS,
        limit=ex.LIMIT,
        jobs=JOBS,
    )
    data["pins.json"] = ex.encode([info])
    for f, b in data.items():
        dest = HERE / f
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(b)
        check(dest.read_bytes() == b, "Changed " + f)
    fixed()
    print(
        len(qs),
        "questions,",
        len(JOBS),
        "batches,",
        sum(map(len, inputs.values())),
        "input tokens per condition",
    )


def fixed():
    info = json.loads(ex.read("pins.json"))
    check(
        info["jobs"] == list(map(list, JOBS))
        and info["limit"] == ex.LIMIT
        and info["threads"] == THREADS
        and info["seed"] == ex.SEED,
        "Changed protocol",
    )
    for f, h in info["files"].items():
        check(ex.sha(source(f)) == h, "Changed file " + f)
    qs = ex.panel()
    check(ex.encode(qs) == ex.read("questions.jsonl"), "Changed questions")
    inputs = json.loads(ex.read("inputs.json"))
    check(set(inputs) == {q["id"] for q in qs}, "Missing input")
    return info, {k: [q for q in qs if q["task"] == k] for k in ex.TASKS}, inputs


def fingerprint(group, inputs):
    ids = [inputs[q["id"]] for q in group]
    return [dict(zip(POSITION, fp, strict=True)) for fp in collect.fingerprint(ids, 20)]


def verify(rows, group, inputs):
    for r, q, pos in zip(rows, group, fingerprint(group, inputs), strict=True):
        check(
            set(r) == set(RAW)
            and r["id"] == q["id"]
            and r["prompt_sha"] == q["prompt_sha"]
            and all(r[k] == v for k, v in pos.items()),
            "Changed prompt or position",
        )
        ex.digit(r)


def ticket(arm, task, rows):
    job_id = [ex.sha(ex.read("pins.json")), arm, task]
    return {"job": job_id, "rows": rows, "sha": ex.sha(ex.encode([job_id, rows]))}


def saved(folder, arm, k, group, inputs):
    packet = json.loads((folder / f"{arm}-{k}.json").read_bytes())
    rows = packet["rows"]
    check(packet == ticket(arm, k, rows), "Wrong batch or receipt")
    verify(rows, group, inputs)
    return rows


def generate(loaded, group, inputs, info):
    import torch
    from transformers import GenerationConfig

    model, _, tok, _, stops = loaded
    positions = fingerprint(group, inputs)
    ids = [collect.tokens(tok, q, False) for q in group]
    check(
        ids == [inputs[q["id"]] for q in group] and pieces(tok) == info["digits"],
        "Changed tokenization",
    )
    width = positions[0]["width"]
    padded = torch.tensor(
        [[tok.pad_token_id] * (width - len(row)) + row for row in ids]
    )
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids])
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=ex.LIMIT,
        pad_token_id=tok.pad_token_id,
        eos_token_id=stops,
        use_cache=True,
        output_logits=True,
        return_dict_in_generate=True,
    )
    with torch.inference_mode():
        out = model.generate(
            input_ids=padded, attention_mask=mask, generation_config=cfg
        )
    check(torch.equal(out.sequences[:, :width], padded), "Prefix changed")
    logits = out.logits[0].float()
    check(
        logits.shape[0] == len(group) and torch.isfinite(logits).all().item(),
        "Invalid logits",
    )
    top = logits.argmax(-1).tolist()
    z = logits.logsumexp(-1).tolist()
    scores = logits[:, info["digits"]].tolist()
    for i, seq in enumerate(out.sequences[:, width:].tolist()):
        end = next((j + 1 for j, t in enumerate(seq) if t in stops), None)
        body = seq[:end]
        check(
            body[0] == top[i] and (end or len(body) == ex.LIMIT),
            "Greedy output changed",
        )
        text = tok.decode(body[:-1] if end else body, skip_special_tokens=False)
        q = group[i]
        yield {
            "id": q["id"],
            "prompt_sha": q["prompt_sha"],
            **positions[i],
            "ids": body,
            "finish": "stop" if end else "length",
            "text": text,
            "top": top[i],
            "digits": scores[i],
            "log_z": z[i],
        }


def process(folder, adapter, arms, out, info, qs, inputs):
    loaded = None
    for a in arms:
        for k, group in qs.items():
            dest = out / f"{a}-{k}.json"
            if dest.exists():
                saved(out, a, k, group, inputs)
                print("Verified saved", dest.name, flush=True)
                continue
            if loaded is None:
                loaded = job.load("q27", folder, adapter, info["model"])
                model = loaded[0]
                run.check_live(model, adapter)
            enabled = a not in ("base", "off")
            start = monotonic()
            with nullcontext() if enabled else model.disable_adapter():
                status = model.get_model_status()
                check(
                    status.enabled is enabled
                    and status.active_adapters == ["default"]
                    and not status.merged_adapters,
                    "Adapter status",
                )
                rows = list(generate(loaded, group, inputs, info))
            verify(rows, group, inputs)
            with dest.open("xb") as f:
                f.write(ex.encode([ticket(a, k, rows)]))
            check(saved(out, a, k, group, inputs) == rows, "Write did not verify")
            if a == "off":
                prior = saved(out, "base", k, group, inputs)
                print(
                    "Control",
                    k,
                    sum(x == y for x, y in zip(prior, rows, strict=True)),
                    "of 20 exact",
                )
            print(dest.name, round(monotonic() - start, 1), "seconds", flush=True)


def collect_all(folder, parts, out):
    info, qs, inputs = fixed()
    collect.prepare(THREADS)
    check(job.current() == info["versions"], "Changed runtime")
    full = verify_parts(parts, info)
    files = info["model"]["files"]
    check(
        not any(out.resolve().is_relative_to(p.resolve()) for p in (folder, parts)),
        "Choose separate output",
    )
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in files if k.endswith(".safetensors")},
        "Unexpected shards",
    )
    check(
        all(collect.sha(folder / k) == h for k, h in files.items()), "Different model"
    )
    print("Verified local model, components and runtime", flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as root:
        whole = Path(root) / "full"
        split.write(whole, full)
        for k, arms in SCHEDULE:
            process(
                folder, whole if k == "full" else parts / k, arms, out, info, qs, inputs
            )
            gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parts", type=Path)
    cli.add_argument("out", type=Path, nargs="?")
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.folder, args.parts)
    elif args.out:
        collect_all(args.folder, args.parts, args.out)
    else:
        cli.error("Supply an output folder")
