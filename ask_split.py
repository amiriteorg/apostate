# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask a local model about two independent records. Reuse an identical question within a claim."""

import argparse
import json
from pathlib import Path

import adapter
import change_study as change
import split_report
import split_study as study
import style
from ask_pair import call
from compute import Compute
from opinion_study import generate, record
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches


def records():
    for case in study.examples():
        for arm in change.ARMS:
            a, b = change.values(case, arm)
            yield {
                "claim": change.claim(case),
                "A": change.note(case, a),
                "B": change.note(case, b),
            }


def prompts(row):
    if (
        not isinstance(row, dict)
        or set(row) != {"claim", "A", "B"}
        or any(
            not isinstance(x, str)
            or not x.strip()
            or len(x.splitlines()) != 1
            or x != x.strip()
            for x in row.values()
        )
    ):
        raise ValueError(
            "Each row needs three nonempty single-line strings named claim, A and B."
        )
    claim = "Claim: " + row["claim"]
    questions = {
        k: f"{k}: {row[k]}\n{claim}\nUse only record {k}. Is the claim true for that record? Reply with exactly YES or NO."
        for k in "AB"
    }
    questions["joint"] = f"A: {row['A']}\nB: {row['B']}\n{claim}\n{change.INSTRUCTION}"
    return questions


def ask(rows, predict, *, compare=False, fresh=False):
    cache = {}
    previous = None
    calls = []
    results = []
    for row in rows:
        queries = prompts(row)
        if fresh or row["claim"] != previous:
            cache.clear()
        previous = row["claim"]
        refs = {}
        for k in ("joint", "A", "B") if compare else ("A", "B"):
            prompt = queries[k]
            if k == "joint" or prompt not in cache:
                cache[prompt] = len(calls)
                calls.append(call(k, prompt, predict))
            refs[k] = cache[prompt]
        answers = {k: split_report.word(calls[refs[k]]["reply"]) for k in "AB"}
        results.append({**answers, "calls": refs})
    return {"calls": calls, "results": results}


def checkpoints(folder, manifest):
    """Continue the same sequence of calls only when the model, settings and inputs match."""
    path = folder / "manifest.json"
    if folder.exists():
        if not path.is_file() or read(path) != manifest:
            raise ValueError(
                "Checkpoints belong to a different run. Choose a new directory."
            )
        files = list(folder.glob("call-*.json"))
        if {f.name for f in files} != {
            f"call-{i + 1:02d}.json" for i in range(len(files))
        }:
            raise ValueError("Missing or unexpected saved call.")
    else:
        folder.mkdir(parents=True, mode=0o700)
        publish(path, manifest)


def arguments(p, argv):
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--out", type=Path, required=True, help="New local JSON file")
    p.add_argument(
        "--checkpoints",
        type=Path,
        help="Save calls and resume from this directory on interruption",
    )
    a = p.parse_args(argv)
    if a.checkpoints and (
        a.checkpoints.resolve().is_relative_to(a.model.resolve())
        or a.checkpoints.resolve() == a.out.resolve()
    ):
        p.error(
            "Choose a checkpoint directory separate from the model and output file."
        )
    if a.out.exists() or a.out.resolve().is_relative_to(a.model.resolve()):
        p.error("Choose a new file outside the checkpoint.")
    return a


def load_records(a, examples, validate):
    if a.test:
        rows = list(examples())
    else:
        with a.records.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows:
            raise ValueError("Provide at least one record.")
        for row in rows:
            validate(row)
    return rows


def run_local(a, rows, schema, respond, **extra):
    """Use one unpadded request per call, with optional per-call checkpoints."""
    model_id = adapter.fingerprint(a.model)
    model, tok, settings = style.setup(
        a.model, Compute(a.device, a.dtype, 1, a.threads)
    )
    meta = {
        "format": schema,
        "model": model_id,
        "system": SYSTEM,
        "questions": fingerprint(rows),
        **extra,
        "settings": {**settings, "max_new_tokens": study.LIMIT},
    }
    if a.checkpoints:
        checkpoints(a.checkpoints, {**meta, "compare": a.test})
    count = 0

    def predict(prompt):
        nonlocal count
        batch = next(batches(tok, model.device, SYSTEM, [prompt], 1))
        count += 1

        def produce():
            return generate(model, tok, batch, study.LIMIT)

        if a.checkpoints:
            key = fingerprint([meta, a.test, count, batch.input_ids[0].tolist()])
            (reply,) = record(a.checkpoints, count, key, produce, True)
        else:
            (reply,) = produce()
        if count % 12 == 0:
            print(count, "calls", flush=True)
        return batch.input_ids[0].tolist(), reply

    data = respond(rows, predict)
    if adapter.fingerprint(a.model) != model_id:
        raise ValueError("The checkpoint changed.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    publish(a.out, {**meta, **data})
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--records", type=Path, help="Local JSON Lines with claim, A and B"
    )
    src.add_argument(
        "--test",
        action="store_true",
        help="Check the published records alone, also asking jointly",
    )
    p.add_argument(
        "--fresh", action="store_true", help="Disable reuse on your own records"
    )
    a = arguments(p, argv)
    if a.test and a.fresh:
        p.error("--fresh is for your own records.")
    rows = load_records(a, records, prompts)
    data = run_local(
        a,
        rows,
        "apostate-ask-split/1",
        lambda rows, predict: ask(rows, predict, compare=a.test, fresh=a.fresh),
        reuse=not a.fresh,
    )
    count = len(data["calls"])
    if not a.test:
        for i, row in enumerate(data["results"], 1):
            print(i, "A", row["A"] or "invalid", "B", row["B"] or "invalid")
    print("Saved", len(rows), "pairs from", count, "calls to", a.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
