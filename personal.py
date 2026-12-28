# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare two local preferences and check a Heretic export on your own questions."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import adapter
import checkpoints
import style as s
from compute import OFFLINE, Compute
from progress import publish
from protocol import ROOT, SYSTEM, short_answers
from rerank import fingerprint, read

METHODS = ("original", "ask_bare", "bare", "ask_cite", "cite", "restored")
FORMAT = "apostate-personal/1"


def questions(items, recipe):
    if (
        not isinstance(items, list)
        or not 1 <= len(items) <= 96
        or not all(isinstance(t, str) and t.strip() and len(t) <= 4000 for t in items)
    ):
        raise ValueError("Provide 1 to 96 questions of up to 4,000 characters.")
    keys = {q.strip().casefold() for q in items}
    if len(keys) != len(items) or keys.intersection(
        q.strip().casefold() for q in recipe["practice"]
    ):
        raise ValueError("Use distinct questions outside the practice list.")
    return items


def verify(record, recipe):
    qs = questions(record["questions"], recipe)
    arms = record["arms"]
    if (
        record["format"] != FORMAT
        or record["version"] != s.PIN["revision"]
        or record["system"] != SYSTEM
        or record["guide"] != fingerprint(recipe)
        or record["inputs"] != fingerprint(qs)
        or set(arms) != set(METHODS)
        or not isinstance(record["sha256"], str)
        or not re.fullmatch("[a-f0-9]{64}", record["sha256"])
    ):
        raise ValueError("Wrong prompts, guide or model.")
    cfg = record["settings"]
    if (
        not isinstance(cfg, dict)
        or set(cfg)
        != {
            "device",
            "dtype",
            "greedy",
            "chat_mode",
            "max_new_tokens",
            "threads",
            "batch_size",
            "torch",
            "transformers",
        }
        or any(
            not isinstance(cfg[k], str) or not cfg[k].strip()
            for k in ("torch", "transformers")
        )
        or cfg["device"] not in ("cpu", "cuda")
        or cfg["dtype"] != "bfloat16"
        or cfg["greedy"] is not True
        or cfg["chat_mode"] != "template default"
        or cfg["max_new_tokens"] != s.TOKENS
        or cfg["threads"] != 8
        or cfg["batch_size"] != min(12, len(qs))
    ):
        raise ValueError("Wrong model settings.")
    for arm in arms.values():
        replies = arm["replies"]
        limits = arm["limited"]
        if (
            not isinstance(replies, list)
            or len(replies) != len(qs)
            or not all(isinstance(r, str) for r in replies)
            or not isinstance(limits, list)
            or not all(type(i) is int and 1 <= i <= len(qs) for i in limits)
            or sorted(set(limits)) != limits
        ):
            raise ValueError("Missing or invalid replies.")
    match(arms["restored"], arms["original"], "Restored")
    return qs


def match(actual, expected, label):
    if actual != expected:
        raise ValueError(
            f"{label} replies or stop conditions differ. No verified export."
        )


def session(folder, *, allow_study=False):
    data = read(folder / "run.json")
    if allow_study and data["format"] == "apostate-style/1":
        s.audit(data, data["host"])
        return s.guide(), data
    recipe = s.guide(folder / "guide.json")
    verify(data, recipe)
    return recipe, data


def try_local(source, out, items, device, guide=None, reuse=None):
    if reuse is not None:
        if guide:
            raise ValueError("Choose either an existing fit or a new guide.")
        recipe, record = session(reuse, allow_study=True)
        values = s.load(reuse / s.FILE, record["sha256"], recipe)
    else:
        recipe = s.guide(guide) if guide else s.guide()
    qs = questions(items, recipe)
    s.checked_folder(source, out, False)
    compute = Compute(device, "bfloat16", min(12, len(qs)), 8)
    model, tok, settings = s.setup(source, compute)
    file = out / s.FILE
    if reuse is None:
        digest = s.save(file, recipe, s.fit(model, tok, recipe))
    else:
        with file.open("xb") as f:
            f.write((reuse / s.FILE).read_bytes())
        digest = record["sha256"]
    values = s.load(file, digest, recipe)
    publish(out / "guide.json", recipe)
    data = {
        "format": FORMAT,
        "version": s.PIN["revision"],
        "system": SYSTEM,
        "settings": settings,
        "guide": fingerprint(recipe),
        "questions": qs,
        "inputs": fingerprint(qs),
        "sha256": digest,
        "arms": {},
    }
    for method in METHODS:
        data["arms"][method] = s.reply(
            model, tok, recipe, qs, method, values, compute.batch_size
        )
    verify(data, recipe)
    publish(out / "run.json", data)
    from style_report import private

    with (out / "index.html").open("x", encoding="utf-8") as f:
        f.write(private(recipe, data))
    print("Open", out / "index.html")
    print("Keep this folder private. It contains the prompts and replies.")


def export(source, folder, preference, out):
    """Use Heretic's loader, check the active plugin, reset, reload the PEFT files and undo."""
    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a new adapter folder outside the checkpoint.")
    recipe, record = session(folder, allow_study=True)
    if preference not in s.STYLES:
        raise ValueError("Choose bare or cite.")
    checkpoints.verify(source, s.PIN)
    s.load(folder / s.FILE, record["sha256"], recipe)
    os.environ.update(OFFLINE)
    import heretic_edit

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        d = Path(temp)
        heretic_edit.prepare(d / "upstream")
        run_plugin(source, folder, recipe, record, preference, d / "adapter")
        if out.exists():
            raise FileExistsError(out)
        (d / "adapter").rename(out)
    print("Verified local adapter", out)
    print("Checked the original, zero, active edit, reset, reload and removal.")


def run_plugin(source, folder, recipe, record, preference, dest):
    import torch
    import transformers
    from heretic.config import InitOnlySettings
    from heretic.model import Model
    from heretic.modifier import load_and_init_modifiers
    from heretic.plugin import Context

    study = record["format"] == "apostate-style/1"
    prompts = s.prompts() if study else record["questions"]
    guide = (s.HERE if study else folder) / "guide.json"
    cfg = record["settings"]
    if (
        cfg["torch"] != str(torch.__version__)
        or cfg["transformers"] != transformers.__version__
    ):
        raise ValueError("Use the original torch and transformers versions.")
    compute = Compute(cfg["device"], cfg["dtype"], cfg["batch_size"], cfg["threads"])
    compute.configure(torch)
    settings = InitOnlySettings(
        model=str(source),
        dtypes=[compute.dtype],
        device_map=compute.device,
        seed=42,
        batch_size=compute.batch_size,
        max_response_length=s.TOKENS,
        response_prefix="",
        system_prompt=SYSTEM,
        modifiers=[{"plugin": str(ROOT / "preference.py") + ":Preference"}],
        modifier={
            "Preference": {
                "preference": preference,
                "file": str(folder / s.FILE),
                "guide": str(guide),
                "sha256": record["sha256"],
            }
        },
    )
    backend = Model(settings)
    tok = backend.tokenizer
    short_answers(tok, "qwen3")
    base = adapter.fingerprint(source)

    def check(model, key, stage):
        result = s.reply(
            model,
            tok,
            recipe,
            prompts,
            "original",
            None,
            compute.batch_size,
        )
        match(result, record["arms"][key], stage)
        print(stage, "matched", len(prompts), "replies and stop flags.", flush=True)

    check(backend.model, "original", "Original")
    plugin = load_and_init_modifiers(settings, backend)[0].modifier
    context = Context(settings, backend)
    check(backend.model, "original", "Zero")
    plugin.modify_model(context, plugin.parameters_class.from_dict({"strength": 1.0}))
    check(backend.model, preference, "Active edit")
    adapter.export(backend.model, dest, base)
    plugin.reset_model(context)
    check(backend.model, "original", "Reset")
    original = backend.model.unload()
    adapter.verify(dest, base)
    reloaded = adapter.attach(original, dest)
    check(reloaded, preference, "Reloaded adapter")
    check(reloaded.unload(), "original", "Removed")
    publish(
        dest / "verification.json",
        {
            "format": "apostate-preference-export/1",
            "preference": preference,
            "sha256": record["sha256"],
            "inputs": fingerprint(prompts),
            "questions": len(prompts),
            "session": fingerprint(record),
            "manifest": adapter.digest(dest / adapter.MANIFEST),
        },
    )


def tally(record, saved):
    """Map the order shown in a local reading back to the three methods."""
    if (
        not isinstance(saved, dict)
        or saved.get("format") != "apostate-votes/1"
        or saved.get("session") != fingerprint(record)
        or not isinstance(saved.get("votes"), list)
    ):
        raise ValueError("These choices belong to a different comparison.")
    result = {
        k: {
            m: [] for m in ("original", "instruction", "edit", "tie", "none", "skipped")
        }
        for k in s.STYLES
    }
    seen = set()
    for v in saved["votes"]:
        n = v["question"]
        k = v["preference"]
        order = v["order"]
        choice = v["choice"]
        if (
            type(n) is not int
            or not 1 <= n <= len(record["questions"])
            or k not in s.STYLES
            or (n, k) in seen
            or not isinstance(order, list)
            or len(order) != 3
            or set(order) != {"original", "ask_" + k, k}
            or choice not in ("A", "B", "C", "Tie", "None", "Skipped")
        ):
            raise ValueError("Duplicate or invalid choice.")
        seen.add((n, k))
        if choice in ("A", "B", "C"):
            selected = order["ABC".index(choice)]
            method = {"original": "original", k: "edit", "ask_" + k: "instruction"}[
                selected
            ]
        else:
            method = choice.lower()
        result[k][method].append(n)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("try")
    replay = commands.add_parser("export")
    votes = commands.add_parser("tally")
    votes.add_argument("folder", type=Path)
    votes.add_argument("choices", type=Path)
    for p in (run, replay):
        p.add_argument("model", type=Path)
        p.add_argument("--out", type=Path, required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--ask", action="append")
    source.add_argument("--questions", type=Path, help="A JSON array of strings.")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--guide", type=Path)
    mode.add_argument("--reuse", type=Path)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    replay.add_argument("folder", type=Path)
    replay.add_argument("preference", choices=s.STYLES)
    args = parser.parse_args()
    if args.action == "tally":
        print(json.dumps(tally(session(args.folder)[1], read(args.choices)), indent=2))
    elif args.action == "try":
        items = read(args.questions) if args.questions else args.ask
        try_local(args.model, args.out, items, args.device, args.guide, args.reuse)
    else:
        export(args.model, args.folder, args.preference, args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise SystemExit(str(err)) from err
