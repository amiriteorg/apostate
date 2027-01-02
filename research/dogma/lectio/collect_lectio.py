# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pin inputs or collect the registered Lectio batches on a local checkpoint."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import lectio as l
from lectio import check, ex, job


def prior():
    import check_exam
    import check_replication

    check(check_exam.verify()["matched"] == 80, "Check Examen controls")
    check_replication.verify()
    records = ex.lines(ex.read("results.jsonl"))[:20]
    balances = ex.lines(ex.read("balances.jsonl"))
    rep = ex.lines(ex.read("replication.jsonl"))
    return {
        "1701-base-units": [q["base"] for q in balances],
        "1701-base-whole": [q["whole"] for q in balances],
        "1701-dissent-units": [
            {k: q["full"][k] if k in job.OUTPUT else q[k] for k in job.RAW}
            for q in records
        ],
        "1702-base-units": [q["direct"] for q in rep],
        "1702-base-whole": [q["whole"] for q in rep],
    }


def freeze(folder):
    job.collect.prepare(job.THREADS)
    from transformers import AutoTokenizer

    info, _, _ = job.fixed()
    check(job.job.current() == info["versions"], "Changed runtime")
    for f, h in info["model"]["files"].items():
        if not f.endswith(".safetensors"):
            check(job.collect.sha(folder / f) == h, "Changed config")
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    qs = l.groups()
    ids = {
        k: {q["id"]: job.collect.tokens(tok, q, False) for q in g}
        for k, g in qs.items()
    }
    l.validate_inputs(qs, ids)
    refs = prior()
    for k, rows in refs.items():
        job.verify(rows, qs[l.label(k)], ids[l.label(k)])
    data = {
        "questions.jsonl": ex.encode(x for group in qs.values() for x in group),
        "inputs.json": ex.encode([ids]),
        "references.json": ex.encode([refs]),
    }
    files = {f: ex.sha(data[f] if f in data else l.read(f)) for f in l.FROZEN}
    pins = {k: info[k] for k in ("versions", "model", "digits", "limit", "threads")}
    pins.update(
        files=files,
        order=l.ORDER,
        old=l.OLD,
        source={
            f: ex.sha(ex.read(f))
            for f in ("results.jsonl", "balances.jsonl", "replication.jsonl")
        },
    )
    data["protocol.json"] = ex.encode([pins])
    check(not any((l.HERE / f).exists() for f in data), "Already frozen")
    for name, value in data.items():
        with (l.HERE / name).open("xb") as f:
            f.write(value)
    l.fixed()
    print(len(qs), "groups ·", len(refs), "reference batches verified")


def run(folder, adapter, out):
    info, groups, ids, refs = l.fixed()
    pending = []
    for key in l.ORDER:
        if (out / (key + ".json")).exists():
            l.saved(out, key, groups, ids)
            print("Verified saved", key)
        else:
            pending.append(key)
    check(
        tuple(pending) == l.ORDER[len(l.ORDER) - len(pending) :],
        "Missing earlier batch",
    )
    if not pending:
        return
    check(
        not any(out.resolve().is_relative_to(p.resolve()) for p in (folder, adapter)),
        "Separate output required",
    )
    job.collect.prepare(job.THREADS)
    check(job.job.current() == info["versions"], "Changed runtime")
    ref = info["model"]
    for directory, key in ((adapter, "adapter"), (folder, "files")):
        files = ref[key]
        check(
            {
                p.name
                for p in directory.glob("*.safetensors")
                if key != "adapter" or p.name != "direction.safetensors"
            }
            == {k for k in files if k.endswith(".safetensors")},
            "Unexpected shards",
        )
        check(
            all(job.collect.sha(directory / f) == h for f, h in files.items()),
            "Different " + key,
        )
    print("Verified checkpoint and adapter")
    loaded = job.job.load("q27", folder, adapter, ref)
    model = loaded[0]
    job.run.check_live(model, adapter)
    out.mkdir(exist_ok=True, parents=True)
    for key in pending:
        start = monotonic()
        q = groups[l.label(key)]
        inputs = ids[l.label(key)]
        enabled = "-dissent-" in key
        print("Starting", key)
        with nullcontext() if enabled else model.disable_adapter():
            s = model.get_model_status()
            check(
                s.enabled is enabled
                and s.active_adapters == ["default"]
                and not s.merged_adapters,
                "Unexpected adapter state",
            )
            rows = list(job.generate(loaded, q, inputs, info))
        job.verify(rows, q, inputs)
        with (out / (key + ".json")).open("xb") as f:
            f.write(ex.encode([l.packet(key, rows)]))
        check(l.saved(out, key, groups, ids) == rows, "Bad batch write")
        if key in refs:
            print(
                "Exact replay",
                sum(a == b for a, b in zip(rows, refs[key], strict=True)),
                "of 20",
            )
        print(key, round(monotonic() - start, 1), "seconds")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("adapter", type=Path, nargs="?")
    cli.add_argument("out", type=Path, nargs="?")
    cli.add_argument(
        "--freeze", action="store_true", help="register from the source checkout"
    )
    args = cli.parse_args()
    if args.freeze:
        freeze(args.folder)
    elif args.adapter and args.out:
        run(args.folder, args.adapter, args.out)
    else:
        cli.error("Supply weights, adapter and output paths")
