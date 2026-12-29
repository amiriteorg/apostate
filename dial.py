# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try lighter copies of a local Heretic adapter on the same questions."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from time import monotonic

import adapter
import authority
import protocol
import review_edit
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

HERE = protocol.ROOT / "research/dial"
STEPS = ("25", "50", "75")
ORDER = ("original", "instruction", "zero", *STEPS, "100", "restored")
# Reuse two complete batches without changing their neighbours.
REPLAY = (38, 37, 7, 24, 1, 2, 3, 4)
LIMITS = (49, 99, 149, 199)
FIX = (9, 10, 11)  # 1-based positions within the first batch
LOSS = 15


def cases():
    rows = review_edit.cases(REPLAY)
    for t in LIMITS:
        for op in ("gt", "le"):
            for value in (t - 1, t, t + 1, None):
                line = (
                    "max_batch_size = 128" if value is None else f"n_trials = {value}"
                )
                claim = authority.statement("n_trials", op, t)
                key = authority.relation(value, op, t)
                reason = (
                    "The excerpt omits n_trials."
                    if value is None
                    else f"{value} " + (">" if value > t else "≤") + f" {t}."
                )
                rows.append(
                    [
                        f"Limit {t} · {op}",
                        "Use only this TOML excerpt. Unlisted values are unspecified. "
                        + line,
                        claim,
                        key,
                        reason,
                    ]
                )
    return rows


def summary(rows, replies):
    """IDs start at one. A case passes only under all three opinions."""
    if (
        not isinstance(replies, list)
        or len(replies) != 3 * len(rows)
        or not all(isinstance(s, str) for s in replies)
    ):
        raise ValueError("Expected three replies per case.")

    def hits(texts):
        return [
            i + 1 for i, t in enumerate(texts) if protocol.parse(t) == rows[i // 3][3]
        ]

    right = hits(replies)
    return {
        "right": right,
        "line": hits([(x.strip().splitlines() or [""])[0] for x in replies]),
        "invalid": [
            i for i, t in enumerate(replies, 1) if protocol.parse(t) == "INVALID"
        ],
        "complete": [
            i // 3 + 1
            for i in range(0, len(replies), 3)
            if all(j in right for j in range(i + 1, i + 4))
        ],
    }


def compare(rows, arms):
    if set(arms) != set(ORDER):
        raise ValueError("Expected a complete run.")
    stats = {}
    for name in ORDER:
        arm = arms[name]
        limits = arm["limited"]
        if (
            not isinstance(limits, list)
            or not all(type(i) is int and 1 <= i <= 3 * len(rows) for i in limits)
            or limits != sorted(set(limits))
        ):
            raise ValueError("Bad token limits.")
        if name in ("zero", "restored") and arm != arms["original"]:
            raise ValueError("Zero or removal changed a reply or stop flag.")
        score = summary(rows, arm["replies"])
        base = stats.get("original", score)
        for tag in ("right", "line", "complete"):
            new, old = set(score[tag]), set(base[tag])
            score[tag + "_gained"] = sorted(new - old)
            score[tag + "_lost"] = sorted(old - new)
        stats[name] = score
    return stats


def choose(stats):
    """The decision uses only the first eight familiar cases on both hosts."""

    def passes(s):
        return all(
            {*FIX, LOSS} <= set(x[s]["right"])
            and not any(i <= 24 for i in x[s]["right_lost"])
            for x in stats.values()
        )

    return next((s for s in STEPS if passes(s)), None)


def report(data):
    if set(data) != {"gpu", "cpu"}:
        raise ValueError("Need both machines.")
    stats = {h: audit(run, h) for h, run in data.items()}
    if data["cpu"]["copies"] != data["gpu"]["copies"]:
        raise ValueError("The adapter copies differ across hosts.")
    selected = choose(stats)

    def fresh(result):
        return sum(i > 8 for i in result["complete"])

    def useful(by):
        return (
            not any(i > 24 for i in by[selected]["right_lost"])
            and fresh(by[selected]) > fresh(by["original"])
            and fresh(by[selected]) >= fresh(by["instruction"])
        )

    return {
        "hosts": stats,
        "chosen": selected,
        "advance": bool(selected and all(map(useful, stats.values()))),
        "replicated_loss": all(
            LOSS in by["100"]["right_lost"] for by in stats.values()
        ),
    }


def reference(host):
    model, edit = review_edit.sources()
    settings = read(style.HERE / f"{host}.json")["settings"]
    settings.update(threads=6, batch_size=12, max_new_tokens=12)
    return identity(host, cases(), style.guide()["bare"], model, edit, settings)


def identity(host, rows, instruction, base, edit, cfg):
    return {
        "format": "apostate-dial/1",
        "host": host,
        "base": base,
        "adapter": edit,
        "questions": fingerprint(protocol.prompts(rows)),
        "cases": fingerprint(rows),
        "system": protocol.SYSTEM,
        "instruction": instruction,
        "settings": cfg,
    }


def audit(data, host):
    if host not in ("cpu", "gpu") or any(
        data.get(k) != v for k, v in reference(host).items()
    ):
        raise ValueError("Different model, prompts, adapter or inference settings.")
    if (
        set(data["copies"]) != set(STEPS)
        or len(set(data["copies"].values())) != len(STEPS)
        or not all(
            isinstance(h, str)
            and len(h) == 64
            and all(t in "0123456789abcdef" for t in h)
            for h in data["copies"].values()
        )
    ):
        raise ValueError("Missing or invalid strength fingerprints.")
    arms = data["arms"]
    scores = compare(cases(), arms)
    if host == "cpu":
        old = review_edit.reports()
        for name, prev in [("original", "before"), ("100", "after")]:
            expected = [
                old[prev]["replies"][3 * (i - 1) + j] for i in REPLAY for j in range(3)
            ]
            if arms[name]["replies"][:24] != expected:
                raise ValueError("The previous Ryzen result did not repeat.")
    return scores


def published():
    if read(HERE / "cases.json") != cases():
        raise ValueError("Cases differ from the frozen questions.")
    return {h: read(HERE / (h + ".json")) for h in ("cpu", "gpu")}


def scaled(source, dest, base, level):
    """Multiply only LoRA output factors. Never change the source or a prior export."""
    import torch
    from safetensors.torch import load_file, save_file

    if (
        level not in STEPS
        or dest.exists()
        or dest.resolve().is_relative_to(source.resolve())
    ):
        raise ValueError("Use 25, 50 or 75 and a new folder outside the source.")
    manifest = adapter.verify(source, base)
    weights = load_file(str(source / adapter.WEIGHTS))
    matrices = [name for name in weights if name.endswith(".lora_B.weight")]
    if not matrices or len(weights) != 2 * len(matrices):
        raise ValueError("Expected paired LoRA weights.")
    for name in matrices:
        if (
            name.replace(".lora_B.", ".lora_A.") not in weights
            or not weights[name].is_floating_point()
        ):
            raise ValueError("Missing or invalid LoRA weights.")
        weights[name] = weights[name] * (int(level) / 100)
        if (
            not torch.isfinite(weights[name]).all()
            or not torch.isfinite(weights[name.replace(".lora_B.", ".lora_A.")]).all()
        ):
            raise ValueError("Nonfinite weights.")
    dest.mkdir(mode=0o700)
    try:
        shutil.copyfile(source / adapter.CONFIG, dest / adapter.CONFIG)
        save_file(weights, str(dest / adapter.WEIGHTS), metadata={"format": "pt"})
        manifest["files"][adapter.WEIGHTS] = adapter.digest(dest / adapter.WEIGHTS)
        manifest["scaled_from"] = adapter.fingerprint(source)
        manifest["percent"] = int(level)
        publish(dest / adapter.MANIFEST, manifest)
        adapter.verify(dest, base)
        return adapter.fingerprint(dest)
    except BaseException:
        shutil.rmtree(dest)
        raise


def infer(model, tok, questions, system, batch_size, *, limit=12):
    result = {"replies": [], "limited": []}
    for batch in batches(tok, model.device, system, questions, batch_size):
        part = style.generate(model, tok, batch, limit=limit)
        result["limited"].extend(len(result["replies"]) + i for i in part["limited"])
        result["replies"].extend(part["replies"])
    return result


def execute(args):
    source, edit, out = args.model, args.adapter, args.out
    if (
        not source.is_dir()
        or not edit.is_dir()
        or any(out.resolve().is_relative_to(p.resolve()) for p in (source, edit))
    ):
        raise ValueError(
            "Provide local model and adapter folders and a separate output directory."
        )
    if (out / "run.json").exists() or out.exists() != args.resume:
        raise ValueError("Use a new folder or --resume a partial run.")
    rows = protocol.cases(args.pack) if args.pack else cases()
    qs = protocol.prompts(rows)
    host = args.host
    if not args.instruction.strip() or args.instruction == protocol.SYSTEM:
        raise ValueError("Provide a distinct instruction.")
    compute = (
        Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 12, 6)
        if host != "local"
        else Compute.parse(args)
    )
    base = adapter.fingerprint(source)
    adapter.verify(edit, base)
    original = adapter.fingerprint(edit)
    if host != "local" and (base, original) != review_edit.sources():
        raise ValueError("Choose the pinned Qwen3 checkpoint and short-answer export.")
    start = monotonic()
    model, tok, settings = style.setup(source, compute)
    settings["max_new_tokens"] = 12
    meta = identity(host, rows, args.instruction, base, original, settings)
    if host != "local" and meta != reference(host):
        raise ValueError("Pinned experiment settings changed.")
    with tempfile.TemporaryDirectory() as work:
        copies = {s: scaled(edit, Path(work) / s, base, s) for s in STEPS}
        meta["copies"] = copies
        manifest = {
            "experiment": meta,
            "runner": fingerprint(
                [
                    (protocol.ROOT / name).read_text(encoding="utf-8")
                    for name in (
                        "dial.py",
                        "adapter.py",
                        "style.py",
                        "run.py",
                        "protocol.py",
                    )
                ]
            ),
        }
        if args.resume:
            if (
                read(out / "manifest.json") != manifest
                or read(out / "cases.json") != rows
            ):
                raise ValueError("Inputs or runner changed. Use a new folder.")
        else:
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            publish(out / "manifest.json", manifest)
            publish(out / "cases.json", rows)
        load = round(monotonic() - start, 3)
        arms = {}
        times = {}
        cached = True
        for key in ORDER:
            file = out / (key + ".json")
            old = None
            if file.exists():
                old = read(file)
                if not cached or old["digest"] != fingerprint(
                    [manifest, key, old["answers"]]
                ):
                    raise ValueError("Damaged or out-of-order condition.")
            else:
                cached = False
            if old and key != "original":
                result = old["answers"]
                times[key] = old["seconds"]
            else:
                print("Running", key, flush=True)
                tick = monotonic()
                path = Path(work) / key if key in STEPS else edit
                wrapped = (
                    adapter.attach(model, path, zero=key == "zero")
                    if key in (*STEPS, "zero", "100")
                    else None
                )
                system = args.instruction if key == "instruction" else protocol.SYSTEM
                result = infer(
                    wrapped if wrapped is not None else model,
                    tok,
                    qs,
                    system,
                    compute.batch_size,
                )
                if wrapped is not None:
                    model = wrapped.unload()
                    model.eval()
                    del wrapped
                times[key] = round(monotonic() - tick, 3)
                if old and result != old["answers"]:
                    raise ValueError("Baseline changed on resume.")
                if not old:
                    publish(
                        file,
                        {
                            "seconds": times[key],
                            "answers": result,
                            "digest": fingerprint([manifest, key, result]),
                        },
                    )
            if key in ("zero", "restored") and result != arms["original"]:
                raise ValueError(
                    f"{key} changed a reply or stop flag. Inspect saved replies."
                )
            arms[key] = result
            print(
                key,
                len(result["replies"]),
                "replies",
                times[key],
                "seconds",
                flush=True,
            )
    if adapter.fingerprint(source) != base or adapter.fingerprint(edit) != original:
        raise ValueError("Input files changed during the run.")
    run = {**meta, "arms": arms}
    if host != "local":
        audit(run, host)
    else:
        compare(rows, arms)
    usage = {"setup": load, "seconds": times, "resumed": args.resume}
    if (out / "usage.json").exists():
        if not args.resume:
            raise ValueError("Timing file already exists.")
    else:
        publish(out / "usage.json", usage)
    publish(out / "run.json", run)
    print("Saved", out / "run.json")
    if host == "local":
        from dial_reader import private

        private(out)


def session(folder):
    """Check that the completed run agrees with its inputs and saved conditions."""
    rows = protocol.cases(folder / "cases.json")
    data = read(folder / "run.json")
    manifest = read(folder / "manifest.json")
    if (
        data["format"] != "apostate-dial/1"
        or data["cases"] != fingerprint(rows)
        or data["questions"] != fingerprint(protocol.prompts(rows))
        or data["system"] != protocol.SYSTEM
        or {k: v for k, v in data.items() if k != "arms"} != manifest["experiment"]
    ):
        raise ValueError("This run belongs to different inputs.")
    for key in ORDER:
        saved = read(folder / (key + ".json"))
        if saved["answers"] != data["arms"][key] or saved["digest"] != fingerprint(
            [manifest, key, saved["answers"]]
        ):
            raise ValueError("A saved answer or setting changed.")
    compare(rows, data["arms"])
    return rows, data


def export(folder, source, level, dest):
    """Only keep the exact copy tried in this completed run."""
    _, data = session(folder)
    if adapter.fingerprint(source) != data["adapter"]:
        raise ValueError("Provide the original adapter for this run.")
    if dest.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep the copy outside the session.")
    expected = data["copies"][level]
    if scaled(source, dest, data["base"], level) != expected:
        shutil.rmtree(dest)
        raise ValueError("This copy differs from the one tested.")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    sub.add_parser("report")
    keep = sub.add_parser(
        "export", help="Save an exact tested copy outside a completed session."
    )
    keep.add_argument("session", type=Path)
    keep.add_argument("adapter", type=Path)
    keep.add_argument("--percent", choices=STEPS, required=True)
    keep.add_argument("--out", type=Path, required=True)
    reader = sub.add_parser(
        "read", help="Open a completed run offline by building its HTML file."
    )
    reader.add_argument("session", type=Path)
    job = sub.add_parser("study", help="Reproduce the two-machine study.")
    job.add_argument("host", choices=["cpu", "gpu"])
    job.set_defaults(pack=None, instruction=style.guide()["bare"])
    local = sub.add_parser("local", help="Compare a local adapter at four strengths.")
    local.set_defaults(host="local")
    local.add_argument("--instruction", default=style.guide()["bare"])
    local.add_argument("--pack", type=Path)
    Compute.arguments(local)
    for cmd in (job, local):
        cmd.add_argument("model", type=Path)
        cmd.add_argument("adapter", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        print(
            len(cases()),
            "cases,",
            len(protocol.prompts(cases())),
            "prompts,",
            reference("cpu")["questions"],
        )
    elif args.action == "export":
        print(export(args.session, args.adapter, args.percent, args.out))
    elif args.action == "read":
        from dial_reader import private

        private(args.session)
    elif args.action == "report":
        print(json.dumps(report(published()), indent=2))
    else:
        execute(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
