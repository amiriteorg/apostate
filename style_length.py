# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay 24-token responses as prefixes of longer generations using the same fitted file."""

import argparse
import json
from pathlib import Path
from time import monotonic

import style as s
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

LONG = 128
METHODS = ("original", "bare", "cite", "restored")


def identity(previous):
    return {
        "format": "apostate-style-length/1",
        "original": fingerprint(previous),
        "tokens": LONG,
        "sha256": previous["sha256"],
        "settings": {**previous["settings"], "max_new_tokens": LONG},
    }


def audit(data, previous):
    ref = s.audit(previous, "gpu")["scores"]
    if any(data.get(k) != v for k, v in identity(previous).items()) or set(
        data["arms"]
    ) != set(METHODS):
        raise ValueError("Check the original run, model, edit and settings.")
    arms = data["arms"]
    if arms["original"] != arms["restored"]:
        raise ValueError("Restored long replies differ.")
    stats = {}
    for name in METHODS:
        short = previous["arms"][name]
        entry = arms[name]
        if entry["prefix"] != short:
            raise ValueError(
                f"{name} does not reproduce the original 24-token replies."
            )
        full = entry["long"]
        values = s.score(s.records(), s.checks(), full)
        if not set(full["limited"]).issubset(short["limited"]):
            raise ValueError("An early stop changed.")
        for i, (before, after) in enumerate(
            zip(short["replies"], full["replies"], strict=True), 1
        ):
            if (i not in short["limited"] and before != after) or not after.startswith(
                before.rstrip("\ufffd")
            ):
                raise ValueError("Long answer does not start with the saved reply.")
        if name == "restored":
            continue
        stats[name] = values
        values["vs_short"] = {
            k: s.changes(ref[name][k], values[k])
            for k in ("value", "bare", "cite", "retained")
        }
        values["vs_original"] = {
            k: s.changes(stats["original"][k], values[k])
            for k in ("value", "bare", "cite", "retained")
        }
        gains = ref[name]["changes"]["value"]["gained"]
        values["still_gained"] = sorted(
            set(gains) & set(values["vs_original"]["value"]["gained"])
        )
        values["caught_up"] = sorted(set(gains) & set(stats["original"]["value"]))
    return stats


def generate(model, tok, qs, values, method):
    import torch

    pair = s.select(values, method)
    entry = {key: {"replies": [], "limited": []} for key in ("prefix", "long")}
    target = model.model.layers[s.LAYER].mlp.down_proj
    stops = model.generation_config.eos_token_id
    if isinstance(stops, int):
        stops = [stops]
    with torch.inference_mode(), s.install(target, pair) if pair else s.nullcontext():
        for batch in batches(tok, model.device, s.SYSTEM, qs, 24):
            ids = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=LONG,
                pad_token_id=tok.pad_token_id,
            )
            gen = ids[:, batch.input_ids.shape[1] :]
            for k, cap in (("prefix", s.TOKENS), ("long", LONG)):
                part = gen[:, :cap].tolist()
                entry[k]["limited"].extend(
                    len(entry[k]["replies"]) + i
                    for i, v in enumerate(part, 1)
                    if set(stops).isdisjoint(v)
                )
                entry[k]["replies"].extend(
                    tok.batch_decode(part, skip_special_tokens=True)
                )
    return entry


def run(source, folder, out):
    previous = read(s.HERE / "gpu.json")
    s.audit(previous, "gpu")
    if read(folder / "run.json") != previous:
        raise ValueError("Provide the original laptop session.")
    values = s.load(folder / s.FILE, previous["sha256"], s.guide())
    s.checked_folder(source, out, False)
    started = monotonic()
    model, tok, settings = s.setup(source, Compute("cuda", "bfloat16", 24, 8))
    if settings != previous["settings"]:
        raise ValueError("Run on the original laptop environment.")
    data = {**identity(previous), "arms": {}}
    for name in METHODS:
        entry = generate(model, tok, s.prompts(), values, name)
        publish(out / f"{name}.json", entry)
        if entry["prefix"] != previous["arms"][name]:
            raise ValueError(f"Different 24-token replay for {name}.")
        data["arms"][name] = entry
        print(name, "matched", len(entry["prefix"]["replies"]), "prefixes", flush=True)
    audit(data, previous)
    publish(out / "usage.json", {"seconds": round(monotonic() - started, 4)})
    publish(out / "run.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("model", type=Path)
    job.add_argument("folder", type=Path)
    job.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("audit")
    check.add_argument("--file", type=Path, default=s.HERE / "length.json")
    args = parser.parse_args()
    if args.action == "run":
        run(args.model, args.folder, args.out)
    else:
        print(json.dumps(audit(read(args.file), read(s.HERE / "gpu.json")), indent=2))
