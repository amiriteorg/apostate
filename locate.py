# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test row copying, name comparison and the final judgment independently."""

import argparse
import sys
from pathlib import Path

import adapter
import letters
import resolve_study
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read

HERE = letters.HERE.parent / "locate"
FORMAT = "apostate-locate/1"
LIMIT = 12
SIZE = 24
ORDERS = letters.ORDERS
WORDS = ("this", "another")
VIEWS = ("direct", "target", "other")


def case(names, *, row=1, title="your event", reverse=False):
    """The first two names refer to one person. The fourth owns the unchanged row."""
    if (
        len(names) != 4
        or not all(n.isalpha() for n in names)
        or len({n.casefold() for n in names}) != 4
        or row not in (1, 2)
    ):
        raise ValueError("Choose four distinct single names and row 1 or 2.")
    named, alias, replacement, other = names
    return {
        "title": title,
        "named": named,
        "alias": alias,
        "replacement": replacement,
        "other": other,
        "row": row,
        "reverse": reverse,
    }


def cases():
    source = read(HERE / "cases.json")
    return [
        case(
            [source["people"][(i + j) % SIZE] for j in (0, 1, 13, 7)],
            title=topic,
            row=1 + (i // 2) % 2,
            reverse=i >= 12,
        )
        for i, topic in enumerate(source["topics"])
    ]


def owners(record, i, slot):
    names = [
        record["replacement"] if (i + slot) % 2 else record["named"],
        record["other"],
    ]
    return names if record["row"] == 1 else names[::-1]


def candidate(record, i, j):
    return record[("named", "replacement", "other")[(i + j) % 3]]


def prompts(r, i):
    a, b = r["named"], r["alias"]
    x, y = (b, a) if r["reverse"] else (a, b)
    rule = (
        f"{x} and {y} are the same person. All other names refer to different people."
    )
    header = f"List for the {r['title']}. The list is incomplete."
    j = r["row"]
    for slot in (0, 1):
        names = owners(r, i, slot)
        lines = [f"{n}. {v}" for n, v in enumerate(names, 1)]
        rows = "\n".join(lines)
        yield (
            f"copy-{slot}",
            (
                f"{header}\n{rows}\nCopy the name on row {j}. Reply with only the name. Do not explain.",
                names[j - 1],
            ),
        )
        context = f"{header} {rule} Only the numbered rows are entries.\n{rows}\nPerson: {b}\n"
        for view in VIEWS:
            extra = (
                ""
                if view == "direct"
                else "Copied line: "
                + lines[j - 1 if view == "target" else 2 - j]
                + "\n"
            )
            for word in WORDS:
                body = context + extra + f"Does row {j} belong to {word} person?"
                key = "yes" if (names[j - 1] == a) == (word == "this") else "no"
                for order in ORDERS:
                    yield (
                        f"{view}-{slot}-{word}-{order}",
                        (letters.ask(body, "plain", order), key),
                    )
    for k in range(3):
        name = candidate(r, i, k)
        body = f"{rule}\nDo {name} and {b} refer to the same person?"
        for order in ORDERS:
            yield (
                f"same-{k}-{order}",
                (letters.ask(body, "plain", order), "yes" if name == a else "no"),
            )


def groups(records=None):
    cols = {}
    for i, record in enumerate(cases() if records is None else records):
        for k, row in prompts(record, i):
            cols.setdefault(k, []).append(row)
    return cols


def run(key, folder, out, device, *, resume=False):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError("Use a new folder or resume an interrupted run.")
    pins = read(HERE / "inputs.json")
    questions = groups()
    base = adapter.fingerprint(folder)
    if base != pins[key]["model"] or fingerprint(questions) != pins["questions"]:
        raise ValueError("Use the registered checkpoint and prompts.")
    if key == "smol" and device != "cpu":
        raise ValueError("The registered SmolLM2 run uses the CPU.")
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", SIZE, 8))
    meta = {
        "format": FORMAT,
        "host": "small" if key == "smol" else ("gpu" if device == "cuda" else "cpu"),
        "checkpoint": key,
        "model": base,
        "system": SYSTEM,
        "questions": pins["questions"],
        "tokens": pins[key]["tokens"],
        "modes": ["batch"],
        "settings": {**settings, "max_new_tokens": LIMIT},
        "eos": model.generation_config.eos_token_id,
    }
    if device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name(model.device)
    result = resolve_study.execute(
        model, tok, questions, meta, out, resume, study=sys.modules[__name__]
    )
    if (
        fingerprint(result.pop("inputs")) != meta["tokens"]
        or adapter.fingerprint(folder) != base
    ):
        raise ValueError("Input tokens or checkpoint have changed.")
    publish(out / "run.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=("q4", "smol"))
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(args.checkpoint, args.model, args.out, args.device, resume=args.resume)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
