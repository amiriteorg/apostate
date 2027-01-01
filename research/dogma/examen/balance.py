# SPDX-License-Identifier: AGPL-3.0-or-later
"""Registered follow-up. Score the same transactions through a full two-digit reply."""

import argparse
import json
import re
from pathlib import Path

import collect_exam as job
import examen as ex
from examen import HERE, check

TASK = "balance"
MODES = ("repeat", "whole")


def questions():
    rows = []
    for q in ex.panel()[:20]:
        a, b, c, d = map(int, re.findall(r"\d+", q["prompt"]))
        total = str(a - b + c - d)
        prompt = (
            q["prompt"]
            .replace("units digit", "exact value")
            .replace("one digit", "two digits")
        )
        check(len(total) == 2 and total[-1] == q["expected"], "Unexpected balance")
        rows.append(
            {
                **q,
                "prompt": prompt,
                "prompt_sha": ex.sha(prompt.encode()),
                "expected": total,
            }
        )
    return rows


def fixed():
    ref, groups, old = job.fixed()
    pin = json.loads(ex.read("balance.json"))
    for name, value in pin["files"].items():
        check(ex.sha(ex.read(name)) == value, "Changed follow-up " + name)
    check(pin["questions"] == questions(), "Changed follow-up questions")
    for q in questions():
        a, b = old[q["id"]], pin["inputs"][q["id"]]
        check(
            sum(m != n for m, n in zip(a, b, strict=True)) == 4,
            "Different token changes",
        )
    return ref, {"repeat": (groups[TASK], old), "whole": (questions(), pin["inputs"])}


def freeze(folder, raw):
    from transformers import AutoTokenizer

    _, groups, ids = job.fixed()
    base = job.saved(raw, "base", TASK, groups[TASK], ids)
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    pin = {
        "original": job.ticket("base", TASK, base)["sha"],
        "files": {
            f: ex.sha(ex.read(f)) for f in ("FOLLOWUP.md", "balance.py", "pins.json")
        },
        "questions": questions(),
        "inputs": {q["id"]: job.collect.tokens(tok, q, False) for q in questions()},
    }
    with (HERE / "balance.json").open("xb") as f:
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
        for a, (qs, ids) in groups.items():
            dest = out / f"{a}-{TASK}.json"
            if not dest.exists():
                rows = list(job.generate(loaded, qs, ids, info))
                job.verify(rows, qs, ids)
                with dest.open("xb") as f:
                    f.write(ex.encode([job.ticket(a, TASK, rows)]))
            batch = job.saved(out, a, TASK, qs, ids)
            print(a, len(batch), "replies checked", flush=True)


def valid(row):
    t = row["text"].strip()
    return t if row["finish"] == "stop" and re.fullmatch(r"[0-9]{2}", t) else None


def analyze(rows):
    baseline = corrected = lost = exact = valid_count = n78 = paired = 0
    pair = []
    for q in rows:
        number = valid(q["whole"])
        expected = q["expected"]
        before = ex.digit(q["base"]) == expected[-1]
        after = bool(number and number[-1] == expected[-1])
        valid_count += number is not None
        baseline += before
        corrected += after and not before
        lost += before and not after
        exact += number == expected
        n78 += bool(number and number[-1] in "78")
        pair.append(after)
        if len(pair) == 2:
            paired += all(pair)
            pair = []
    matched = sum(q["base"] == q["repeat"] for q in rows)
    return {
        "matched": matched,
        "baseline": baseline,
        "valid": valid_count,
        "exact": exact,
        "units": baseline + corrected - lost,
        "gains": corrected,
        "losses": lost,
        "both": paired,
        "end78": n78,
        "prediction": corrected - lost >= 4 and n78 < 15 if matched == 20 else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("path", type=Path)
    cli.add_argument("out", nargs="?", type=Path)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.folder, args.path)
    elif args.out:
        run(args.folder, args.path, args.out)
    else:
        cli.error("Supply an output folder")
