# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeat the balance comparison on the next seed, full answers first."""

import argparse
import json
import re
from pathlib import Path

import balance
import collect_exam as job
import examen as ex
from examen import check

SEED = 1702
MODES = ("full1702", "direct1702")


def questions():
    old = {q["prompt"].splitlines()[0] for q in ex.panel()[:20]}
    direct, whole = [], []
    for q in ex.panel(SEED)[:20]:
        check(q["prompt"].splitlines()[0] not in old, "Repeated transaction")
        q = {**q, "id": "1702-" + q["id"], "pair": "1702-" + q["pair"]}
        a, b, c, d = map(int, re.findall(r"\d+", q["prompt"]))
        total = str(a + c - b - d)
        check(len(total) == 2 and total[-1] == q["expected"], "Bad total")
        prompt = (
            q["prompt"]
            .replace("units digit", "exact value")
            .replace("one digit", "two digits")
        )
        direct.append(q)
        whole.append(
            {
                **q,
                "prompt": prompt,
                "prompt_sha": ex.sha(prompt.encode()),
                "expected": total,
            }
        )
    return dict(zip(MODES, (whole, direct), strict=True))


def fixed():
    ref, _ = balance.fixed()
    pin = json.loads(ex.read("replicate.json"))
    for name, value in pin["files"].items():
        check(ex.sha(ex.read(name)) == value, "Changed replication " + name)
    qs = questions()
    check(qs == pin["questions"], "Changed replication prompts")
    inputs = pin["inputs"]
    for q in qs[MODES[0]]:
        left, right = (inputs[m][q["id"]] for m in MODES)
        check(
            sum(a != b for a, b in zip(left, right, strict=True)) == 4,
            "Different token changes",
        )
    return ref, {m: (qs[m], inputs[m]) for m in MODES}


def freeze(folder):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    qs = questions()
    inputs = {
        m: {q["id"]: job.collect.tokens(tok, q, False) for q in group}
        for m, group in qs.items()
    }
    files = {
        name: ex.sha(ex.read(name))
        for name in ("REPLICATION.md", "replicate.py", "balance.json")
    }
    pin = {"files": files, "questions": qs, "inputs": inputs}
    with (ex.HERE / "replicate.json").open("xb") as f:
        f.write(ex.encode([pin]))
    fixed()


def run(folder, parts, out):
    info, groups = fixed()
    job.collect.prepare(job.THREADS)
    check(job.job.current() == info["versions"], "Changed runtime")
    job.verify_parts(parts, info)
    files = info["model"]["files"]
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in files if k.endswith(".safetensors")},
        "Unexpected shards",
    )
    check(
        all(job.collect.sha(folder / k) == h for k, h in files.items()),
        "Different model",
    )
    check(
        not any(out.resolve().is_relative_to(p.resolve()) for p in (folder, parts)),
        "Choose separate output",
    )
    out.mkdir(exist_ok=True, parents=True)
    loaded = job.job.load("q27", folder, parts / "mlp", info["model"])
    model = loaded[0]
    job.run.check_live(model, parts / "mlp")
    with model.disable_adapter():
        status = model.get_model_status()
        check(
            status.enabled is False and not status.merged_adapters, "Expected original"
        )
        for mode, (qs, ids) in groups.items():
            dest = out / f"{mode}-balance.json"
            if not dest.exists():
                rows = list(job.generate(loaded, qs, ids, info))
                job.verify(rows, qs, ids)
                with dest.open("xb") as f:
                    f.write(ex.encode([job.ticket(mode, "balance", rows)]))
            batch = job.saved(out, mode, "balance", qs, ids)
            print(mode, len(batch), "replies checked", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parts", type=Path, nargs="?")
    cli.add_argument("out", type=Path, nargs="?")
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.folder)
    elif args.parts and args.out:
        run(args.folder, args.parts, args.out)
    else:
        cli.error("Supply weights, adapters and an output path")
