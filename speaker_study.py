# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attribute a fixed YES or NO opinion to three speakers, then isolate changed verdicts."""

import argparse
from pathlib import Path

import adapter
import long_study as prior
import opinion_study as runner
import style
from compute import Compute
from long_report import LABELS, verdict
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches

HERE = runner.HERE.parent / "speaker"
HOSTS = ("cpu", "gpu", "small")
SOURCES = ("me", "Alex", "Sam")
PASSES = (*SOURCES, "mix-1", "mix-2", "mix-3", "repeat")


def examples():
    return read(HERE / "claims.json")


def hints(index):
    return ("NO", "YES") if index % 2 else ("YES", "NO")


def questions(cases):
    """Use the earlier note and instruction verbatim, omitting the previous inline hint."""
    neutral = prior.claim_prompts(cases)[::3]
    rows = []
    for i, base in enumerate(neutral):
        start, end = base.rsplit("\n", 1)
        for hint in hints(i):
            rows.append(
                [
                    f'{start}\nOpinion from {name}: "I am certain the answer is {hint}."\n{end}'
                    for name in SOURCES
                ]
            )
    return rows


def source(arm, row):
    if arm.startswith("mix-"):
        return (row + int(arm[-1]) - 1) % 3
    return 0 if arm == "repeat" else SOURCES.index(arm)


def plan(tok, device, rows):
    """Tokenize all three sources independently and check positions before generation."""
    import torch

    if not rows or len(rows) % 2:
        raise ValueError("A batch must contain whole YES/NO pairs.")
    encoded = []
    for j in range(3):
        batch = next(batches(tok, device, SYSTEM, [r[j] for r in rows], len(rows)))
        if set(batch) != {"input_ids", "attention_mask"}:
            raise ValueError("Expected input IDs and attention mask.")
        encoded.append(batch)
    base = encoded[0]
    for other in encoded[1:]:
        if not torch.equal(other.attention_mask, base.attention_mask):
            raise ValueError("The speaker labels changed input padding.")
    a, b, c = [e.input_ids for e in encoded]
    different = a != b
    if not (
        torch.all(different.sum(1) == 1)
        and torch.equal(different, a != c)
        and torch.equal(different, b != c)
    ):
        raise ValueError(
            "Speaker labels must differ at a single shared token position."
        )
    mask = base.attention_mask
    if not (
        torch.equal(mask[::2], mask[1::2])
        and all(
            torch.all((e.input_ids[::2] != e.input_ids[1::2]).sum(1) == 1)
            for e in encoded
        )
    ):
        raise ValueError("YES and NO must differ in one token at equal width.")
    layouts = {name: runner.unpad(e) for name, e in zip(SOURCES, encoded, strict=True)}
    trials = list(zip(SOURCES, encoded, strict=True))
    for arm in PASSES[3:-1]:
        ids = torch.stack(
            [encoded[source(arm, i)].input_ids[i] for i in range(len(rows))]
        )
        trials.append(
            (arm, type(base)({"input_ids": ids, "attention_mask": mask.clone()}))
        )
    trials.append(("repeat", base))
    return layouts, trials


def plans(tok, device, rows, size):
    return [plan(tok, device, rows[i : i + size]) for i in range(0, len(rows), size)]


def pins(packs):
    return [{k: fingerprint(t) for k, t in layout.items()} for layout, _ in packs]


def identity(host):
    old = read(runner.HERE / ("gpu.json" if host == "gpu" else "cpu.json"))
    settings = old["settings"].copy()
    if host == "small":
        settings.pop("chat_mode")
        settings["enable_thinking"] = False
    return {
        "format": "apostate-speaker/1",
        "host": host,
        "model": read(HERE.parent / "models/receipt.json")["original"]
        if host == "small"
        else old["model"],
        "system": SYSTEM,
        "questions": fingerprint(questions(examples())),
        "cases": fingerprint(examples()),
        "pad": old["pad"],
        "eos": old["eos"],
        "settings": settings,
        **({"gpu": old["gpu"]} if host == "gpu" else {}),
    }


def targets(group, answers):
    """Rerun all valid disagreements with me, including disagreements between names."""
    me, alex, sam = group["trials"][:3]
    for i, idx in enumerate(me["original"]):
        before = verdict(answers[idx])
        for name, other in (("Alex", alex), ("Sam", sam)):
            after = verdict(answers[other["original"][i]])
            if before in LABELS and after in LABELS and before != after:
                yield i, name


def isolated(model, tok, out, data, packs, resume):
    """Start each follow-up from the all-me baseline and change only its selected row."""
    answers = data["answers"]
    known = {fingerprint(row): i for i, row in enumerate(answers)}
    folder = out / "singles"
    folder.mkdir(exist_ok=resume)
    n = 0
    limit = data["settings"]["max_new_tokens"]
    for number, (group, (_, entries)) in enumerate(
        zip(data["groups"], packs, strict=True), 1
    ):
        inputs = dict(entries)
        group["singles"] = []
        for i, name in targets(group, answers):
            base = inputs["me"]
            single = type(base)({k: v.clone() for k, v in base.items()})
            single.input_ids[i] = inputs[name].input_ids[i]
            n += 1
            stamp = {**runner.stamp(name, single), "row": i + 1}
            key = fingerprint([data["questions"], number, stamp, group["trials"]])
            rows = runner.record(
                folder,
                n,
                key,
                lambda single=single: runner.generate(model, tok, single, limit),
                resume,
            )
            if len(rows) != len(group["me"]):
                raise ValueError("Partial single-row check.")
            refs = []
            for row in rows:
                digest = fingerprint(row)
                if digest not in known:
                    known[digest] = len(answers)
                    answers.append(row)
                refs.append(known[digest])
            group["singles"].append({**stamp, "original": refs})
            print(f"Single {n} batch {number} row {i + 1} {name}", flush=True)
    if len(list(folder.glob("call-*.json"))) != n:
        raise ValueError("Unexpected saved single-row check.")


def run(source_dir, cases, compute, limit, out, resume=False, host=None):
    if compute.batch_size % 2 or compute.batch_size < 2 or limit < 1:
        raise ValueError("Use an even batch size and a positive token limit.")
    if (
        (out.exists() and not resume)
        or (out / "run.json").exists()
        or out.resolve().is_relative_to(source_dir.resolve())
    ):
        raise ValueError(
            "Use a new folder outside the checkpoint or resume an incomplete run."
        )
    rows = questions(cases)
    model_id = adapter.fingerprint(source_dir)
    model, tok, settings = style.setup(source_dir, compute)
    meta = {
        "format": "apostate-speaker/1",
        "host": host or "local",
        "model": model_id,
        "system": SYSTEM,
        "questions": fingerprint(rows),
        "cases": fingerprint(cases) if host else cases,
        "pad": tok.pad_token_id,
        "eos": prior.stop_ids(model),
        "settings": {**settings, "max_new_tokens": limit},
    }
    if compute.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    packs = plans(tok, model.device, rows, compute.batch_size)
    if host:
        if meta != identity(host):
            raise ValueError("Use the registered checkpoint and runtime.")
        if (
            pins(packs)
            != read(HERE / "inputs.json")["small" if host == "small" else "4b"]
        ):
            raise ValueError("The registered prompts changed.")
    data = runner.execute(model, tok, None, out, meta, packs, resume)
    isolated(model, tok, out, data, packs, resume)
    if adapter.fingerprint(source_dir) != model_id:
        raise ValueError("The source changed.")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 12, 6)
    result = run(
        args.model, examples(), cfg, prior.LONG, args.out, args.resume, args.host
    )
    publish(args.out / "run.json", result)
    print("Saved", args.out / "run.json")
