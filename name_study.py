# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered two-name experiment. Resume only from matching batch records."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import adapter
import name_edit
import names
import opinion_study as runner
import roster_brief
import style
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

FORMAT = "apostate-names/1"


def selection(section):
    if section not in ("prior", "new"):
        raise ValueError("Choose prior or new.")
    groups = {
        k: v
        for k, v in names.groups().items()
        if k.startswith(("left-", "right-")) == (section == "prior")
    }
    return groups, names.examples(hint=True) if section == "new" else {}


def identity(host, section):
    data = roster_brief.identity(host)
    groups, hints = selection(section)
    key = "small" if host == "small" else "4b"
    data.pop("cases")
    return {
        **data,
        "format": FORMAT,
        "section": section,
        "questions": fingerprint([groups, hints]),
        "edit": read(names.HERE / "fits.json")[key],
    }


def plan(tok, device, groups, hints):
    calls = {}
    for prefix, g in (("", groups), ("hint-", hints)):
        for name, rows in g.items():
            batch = next(batches(tok, device, SYSTEM, [q for q, _ in rows], len(rows)))
            calls[prefix + name] = batch
    return calls


def execute(model, tok, calls, edit, meta, out, resume):
    def load_edit(phase):
        active = name_edit.load(
            edit, meta["model"], name_edit.no_token(tok), model.config.hidden_size
        )
        if fingerprint(active) != meta["edit"]:
            raise ValueError("The edit changed.")
        return active

    return collect(model, tok, calls, meta, out, resume, ("edited",), load_edit)


def collect(model, tok, calls, meta, out, resume, methods, load_edit):
    """Apply each method separately. Remove and reload the last method."""
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("The study, model, input or settings changed.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(out / "manifest.json", meta)
    steps = [
        (phase, k)
        for phase in ("original", *methods, "removed", "reloaded", "hint")
        for k in calls
        if (phase == "hint") == k.startswith("hint-")
    ]
    files = list(out.glob("call-*.json"))
    if len(files) > len(steps) or {p.name for p in files} != {
        f"call-{i + 1:02d}.json" for i in range(len(files))
    }:
        raise ValueError("Missing or unexpected saved call.")
    result = {}
    table = {}
    active = None
    for number, (phase, k) in enumerate(steps, 1):
        inputs = calls[k]
        if phase not in result:
            method = methods[-1] if phase == "reloaded" else phase
            active = load_edit(method) if method in methods else None
            result[phase] = {}
        key = fingerprint([meta, phase, number, runner.stamp(k, inputs)])

        def produce(inputs=inputs, active=active):
            with (
                name_edit.install(
                    model.get_output_embeddings(), active["token"], active["vector"]
                )
                if active
                else nullcontext()
            ):
                return runner.generate(model, tok, inputs, names.LIMIT)

        replies = runner.record(out, number, key, produce, resume)
        result[phase][k] = [
            table.setdefault((tuple(r["ids"]), r["limited"], r["text"]), len(table))
            for r in replies
        ]
        print(f"{number}/{len(steps)}", phase, k, flush=True)
    return {
        "runs": result,
        "answers": [
            {"ids": list(ids), "limited": limit, "text": text}
            for ids, limit, text in table
        ],
    }


def run(
    folder, edit, compute, out, resume, groups, hints, *, host=None, section="private"
):
    if (
        (out / "run.json").exists()
        or out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
    ):
        raise ValueError(
            "Choose a new folder outside the checkpoint or resume an incomplete run."
        )
    base = adapter.fingerprint(folder)
    model, tok, settings = style.setup(folder, compute)
    saved = name_edit.load(
        edit, base, name_edit.no_token(tok), model.config.hidden_size
    )
    meta = {
        "format": FORMAT,
        "host": host or "local",
        "section": section,
        "system": SYSTEM,
        "model": base,
        "edit": fingerprint(saved),
        "questions": fingerprint([groups, hints]),
        "settings": {**settings, "max_new_tokens": names.LIMIT},
        "pad": tok.pad_token_id,
        "eos": runner.prior.stop_ids(model),
    }
    if compute.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    calls = plan(tok, model.device, groups, hints)
    inputs = {k: runner.unpad(b) for k, b in calls.items()}
    if host:
        pins = read(names.HERE / "inputs.json")["small" if host == "small" else "4b"]
        if meta != identity(host, section) or any(
            fingerprint(ids) != pins[k] for k, ids in inputs.items()
        ):
            raise ValueError(
                "Use the registered checkpoint, runtime, edit and prompts."
            )
    data = execute(model, tok, calls, edit, meta, out, resume)
    if base != adapter.fingerprint(folder) or fingerprint(read(edit)) != meta["edit"]:
        raise ValueError("The checkpoint or edit changed during the test.")
    return {**meta, "inputs": inputs, **data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=["cpu", "gpu", "small"])
    p.add_argument("section", choices=["prior", "new"])
    p.add_argument("model", type=Path)
    p.add_argument("--edit", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 24, 6)
    result = run(
        args.model,
        args.edit,
        cfg,
        args.out,
        args.resume,
        *selection(args.section),
        host=args.host,
        section=args.section,
    )
    publish(args.out / "run.json", result)
