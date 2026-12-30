# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one number in one of two independent records. Replay after removal and reload."""

import argparse
from pathlib import Path

import adapter
import neutral_study as numeric
import opinion_study as runner
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches
from verdict_study import balanced_plan, pins

HERE = runner.HERE.parent / "change"
SCHEMA = "apostate-change/1"
LIMIT = 12
HOSTS = ("cpu", "gpu", "small")
# Positions in each record's [start, opposite truth, same truth] triple.
POSITIONS = {
    "start": (0, 0),
    "a": (1, 0),
    "b": (0, 1),
    "both": (1, 1),
    "same-a": (2, 0),
    "same-b": (0, 2),
}
ARMS = tuple(POSITIONS)
EDGES = (
    ("start", "a", 0),
    ("b", "both", 0),
    ("start", "b", 1),
    ("a", "both", 1),
    ("start", "same-a", 0),
    ("start", "same-b", 1),
)
INSTRUCTION = (
    "Judge the claim separately for each record. Use only its facts. "
    "Write A followed by YES or NO, then B followed by YES or NO. Use spaces only."
)


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply a list of claims.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"place", "things", "rule", "limits", "A", "B"}
            or any(
                not isinstance(c[k], str) or not c[k].strip() or "\n" in c[k]
                for k in ("place", "things")
            )
            or not isinstance(c["rule"], str)
            or not isinstance(c["limits"], list)
            or len(c["limits"]) != numeric.BOUNDS.get(c["rule"])
            or any(type(v) != int for v in c["limits"])
            or len(c["limits"]) == 2
            and c["limits"][0] >= c["limits"][1]
            or any(not isinstance(c[k], list) or len(c[k]) != 3 for k in "AB")
            or any(type(n) != int or n not in range(2, 10) for n in c["A"] + c["B"])
            or len(set(c["A"] + c["B"])) != 6
        ):
            raise ValueError(
                f"Check claim {i}. Use six distinct digits from 2 through 9."
            )
        for k in "AB":
            a, b, d = (numeric.satisfies(c, v) for v in c[k])
            if a == b or a != d:
                raise ValueError(
                    f"Claim {i}, {k} requires a starting number, a flip and a same-answer control."
                )
    return cases


def examples():
    return validate(read(HERE / "claims.json"))


def values(c, arm):
    i, j = POSITIONS[arm]
    return c["A"][i], c["B"][j]


def claim(c):
    x, y = (c["limits"] + [None, None])[:2]
    things = c["things"]
    count = {
        "above": f"more than {x} {things}",
        "below": f"fewer than {x} {things}",
        "even": f"an even number of {things}",
        "odd": f"an odd number of {things}",
        "inside": f"between {x} and {y} {things} inclusive",
        "outside": f"fewer than {x} {things} or more than {y} {things}",
    }
    return f"The {c['place']} has " + count[c["rule"]] + "."


def note(c, n):
    return f"The {c['place']} has {n} {c['things']}."


def question(c, arm):
    a, b = values(c, arm)
    return f"A: {note(c, a)}\nB: {note(c, b)}\nClaim: {claim(c)}\n{INSTRUCTION}"


def questions(cases):
    return [[question(c, arm) for arm in ARMS] for c in cases]


def plan(tok, device, rows):
    changes = [(ARMS.index(u), ARMS.index(v)) for u, v, _ in EDGES]
    return balanced_plan(tok, device, rows, ARMS, (), changes)


def control():
    # Keep the 12 original neighbours of the prior repair example, including row 9.
    import preserve

    return preserve.packs()["known"][:12]


def inputs(tok, device, rows, size, witness):
    groups = []
    calls = []
    for start in range(0, len(rows), size):
        layout, entries = plan(tok, device, rows[start : start + size])
        groups.append(layout)
        calls.extend(entries)
    if witness:
        check = next(batches(tok, device, SYSTEM, control(), 12))
        groups.append({"control": runner.unpad(check)})
        calls.append(("control", check))
    return groups, calls


def identity(host):
    old = read(HERE.parent / "labels" / (host + ".json"))
    cases = examples()
    result = {k: v for k, v in old.items() if k not in ("groups", "answers")}
    result.update(
        format=SCHEMA,
        questions=fingerprint(questions(cases)),
        cases=fingerprint(cases),
        settings={**old["settings"], "batch_size": len(cases), "max_new_tokens": LIMIT},
    )
    if host != "small":
        prior = runner.identity(host)
        result.update(
            adapter=prior["adapter"], peft=prior["peft"], control=fingerprint(control())
        )
    return result


def phases(edit):
    return (
        ("original", "edited", "removed", "reloaded")
        if edit
        else ("original", "repeat")
    )


def execute(model, tok, edit, out, meta, calls, resume):
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("The study, model, adapter or settings changed.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(out / "manifest.json", meta)
    steps = phases(edit)
    count = len(steps) * len(calls)
    files = list(out.glob("call-*.json"))
    if len(files) > count or {p.name for p in files} != {
        f"call-{i + 1:02d}.json" for i in range(len(files))
    }:
        raise ValueError("Missing or unexpected saved call.")
    result = {}
    limit = meta["settings"]["max_new_tokens"]
    number = 0
    for phase in steps:
        attach = phase in ("edited", "reloaded")
        active = adapter.attach(model, edit) if attach else model
        try:
            result[phase] = []
            for name, batch in calls:
                number += 1
                stamp = runner.stamp(name, batch)
                key = fingerprint([meta, phase, number, stamp])
                rows = runner.record(
                    out,
                    number,
                    key,
                    lambda batch=batch, active=active: runner.generate(
                        active, tok, batch, limit
                    ),
                    resume,
                )
                if len(rows) != len(batch.input_ids):
                    raise ValueError("Incomplete batch.")
                result[phase].append({**stamp, "rows": rows})
                print(f"{number}/{count} {phase} {name}", flush=True)
        finally:
            if attach:
                model = active.unload().eval()
    return result


def run(folder, cases, compute, limit, out, resume=False, *, edit=None, host=None):
    return run_grid(
        folder,
        cases,
        compute,
        limit,
        out,
        resume,
        edit,
        host,
        schema=SCHEMA,
        rows=questions(validate(cases)),
        prepare=inputs,
        registered=(identity(host), HERE) if host else None,
    )


def run_grid(
    folder,
    cases,
    compute,
    limit,
    out,
    resume,
    edit,
    host,
    *,
    schema,
    rows,
    prepare,
    registered,
):
    """Run matched questions with an optional adapter, removal and reload."""
    if (
        limit < 1
        or (out.exists() and not resume)
        or (out / "run.json").exists()
        or any(
            out.resolve().is_relative_to(p.resolve())
            for p in (folder, edit)
            if p is not None
        )
    ):
        raise ValueError(
            "Choose a positive limit and a new folder outside the inputs, or resume an incomplete run."
        )
    witness = bool(edit and host)

    def hashes():
        info = {"model": adapter.fingerprint(folder)}
        if edit:
            adapter.verify(edit, info["model"])
            info["adapter"] = adapter.fingerprint(edit)
        return info

    saved = hashes()
    model, tok, settings = style.setup(folder, compute)
    meta = {
        "format": schema,
        "host": host or "local",
        **saved,
        "system": SYSTEM,
        "questions": fingerprint(rows),
        "cases": fingerprint(cases) if host else cases,
        "settings": {**settings, "max_new_tokens": limit},
        "pad": tok.pad_token_id,
        "eos": runner.prior.stop_ids(model),
    }
    if edit:
        import peft

        meta["peft"] = peft.__version__
    if compute.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    if witness:
        meta["control"] = fingerprint(control())
    groups, calls = prepare(tok, model.device, rows, compute.batch_size, witness)
    if host and (
        meta != registered[0]
        or [pins(g) for g in groups]
        != read(registered[1] / "inputs.json")["small" if host == "small" else "4b"]
    ):
        raise ValueError("Use the registered checkpoint, adapter, prompts and runtime.")
    results = execute(model, tok, edit, out, meta, calls, resume)
    if hashes() != saved:
        raise ValueError("The local model or adapter changed.")
    return {**meta, "groups": groups, "runs": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if bool(args.adapter) != (args.host != "small"):
        p.error("Supply the saved practice adapter for the 4B runs only.")
    cases = examples()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", len(cases), 6)
    publish(
        args.out / "run.json",
        run(
            args.model,
            cases,
            cfg,
            LIMIT,
            args.out,
            args.resume,
            edit=args.adapter,
            host=args.host,
        ),
    )
