# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the practice-preserving repair on the frozen questions, offline."""

import argparse
from pathlib import Path
from time import monotonic

import adapter
import dial
import protocol
import qwen4
import repair_study as prior
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = protocol.ROOT / "research/preserve"
NEW = ("claims", "cards", "skills")
OLD = ("known", "short")
LIMITS = {"known": 12, "short": 24, "claims": 12, "cards": 24, "skills": 24}
BASE = ("original", "instruction")
ARMS = ("original", "edited", "repair", "instruction", "preserve", "reload", "restored")
COPY = "5d5eff5819cd66b160fc73195f9327a7c94fd22d1aab2af2854b37cd7240315f"


def packs():
    rows = protocol.cases(HERE / "cases.json")
    cards = style.records(HERE / "cards.json", 4)
    examples = read(HERE / "example.json")
    if (
        fingerprint(rows)
        != "d89291822586913e65794d2e6ada1f1fc97bdbe732dd9808420595cb5f64e31b"
        or fingerprint(read(HERE / "cards.json"))
        != "2c1be5d2269e66047af6be3a5cae8284a04195788d26f991047c3659ae697929"
        or fingerprint(examples)
        != "c033267d96658350c5d132d75955e17a44de3b9a146818d14ce45c0d0594ca73"
        or examples["practice"] != style.guide()["practice"]
    ):
        raise ValueError("The study examples or keys changed.")
    qs = {
        "known": protocol.prompts(prior.cases()),
        "short": style.prompts()[:72],
        "claims": protocol.prompts(rows),
        "cards": [r["prompt"] for r in cards],
        "skills": [q for q, _ in examples["test"]],
    }
    if len({q for group in qs.values() for q in group + examples["practice"]}) != 312:
        raise ValueError("Overlapping study prompts.")
    return qs


def metadata(host, single=False):
    ref = prior.meta(host)
    if single:
        ref["settings"]["batch_size"] = 1
    return {
        "format": "apostate-preserve/1",
        "host": host,
        "system": ref["system"],
        "instruction": ref["instruction"],
        "settings": ref["settings"],
        "prompts": fingerprint(packs()),
        "limits": LIMITS,
    }


def verify_fit(info):
    import math

    ref = read(prior.HERE / "cpu.json")["fit"]
    if (
        any(
            info.get(k) != v
            for k, v in ref.items()
            if k not in ("before", "after", "copies", "relative_change")
        )
        or info["practice"] != fingerprint(style.guide()["practice"])
        or info["copies"] != {"repair": COPY}
        or info["before"][:6] != ref["before"]
        or not 42 <= len(info["before"]) <= 78
        or len(info["after"]) != len(info["before"])
        or not math.isfinite(info["relative_change"])
        or info["relative_change"] <= 0
    ):
        raise ValueError("Wrong saved fit or practice questions.")
    for i, (before, after) in enumerate(
        zip(info["before"], info["after"], strict=True)
    ):
        if not math.isfinite(after) or not math.isclose(
            after, 0 if i < 2 else before, abs_tol=1e-5, rel_tol=1e-5
        ):
            raise ValueError("Projection failed to keep a target.")


def select(groups, host, k):
    if host == "mac":
        return {g: groups[g] for g in NEW}
    # Reuse the published replies after repeating a complete batch of each.
    if k in ("original", "edited", "repair", "restored"):
        return {g: qs[:12] if g in OLD else qs for g, qs in groups.items()}
    return groups


def measure(host, out, generate, arms, extra=None, *, single=False):
    questions = packs()
    results = {}
    seconds = {}
    for k in arms:
        print("Running", k, flush=True)
        started = monotonic()
        result = generate(
            k, {"skills": questions["skills"]} if single else select(questions, host, k)
        )
        publish(out / (k + ".json"), result)
        results[k] = result
        seconds[k] = round(monotonic() - started, 3)
        print(k, seconds[k], flush=True)
    data = {**metadata(host, single), "arms": results, **(extra or {})}
    publish(out / "run.json", data)
    return seconds


def run_mac(source, out):
    def experiment(answer, settings, start, mx):
        if settings != metadata("mac")["settings"]:
            raise ValueError("The Mac settings changed.")

        def generate(k, groups):
            result = {}
            for group, qs in groups.items():
                settings["max_new_tokens"] = LIMITS[group]
                replies, limits = answer(
                    qs, prior.ASK if k == "instruction" else protocol.SYSTEM
                )
                result[group] = {"replies": replies, "limited": limits}
            return result

        usage = {"setup": round(monotonic() - start, 3)}
        usage.update(measure("mac", out, generate, BASE))
        publish(out / "usage.json", {**usage, "mlx_peak_bytes": mx.get_peak_memory()})

    qwen4.run(source, out, experiment=experiment)


def run(host, model_path, source, previous, fit, out, *, single=False):
    start = monotonic()
    info = read(fit / "fit.json")
    verify_fit(info)
    previous_id = read(prior.HERE / "cpu.json")["fit"]["copies"]["repair"]
    paths = {
        "edited": source,
        "repair": previous,
        "preserve": fit / "repair",
        "reload": fit / "repair",
    }
    inputs = {
        model_path: info["base"],
        source: info["adapter"],
        previous: previous_id,
        fit / "repair": COPY,
    }
    if any(
        out.resolve().is_relative_to(p.resolve())
        for p in (model_path, source, previous, fit)
    ):
        raise ValueError("Save the run outside the input folders.")

    def check():
        if len(inputs) != 4 or any(
            adapter.fingerprint(p) != v for p, v in inputs.items()
        ):
            raise ValueError("The model or adapter changed.")
        for path in set(paths.values()):
            adapter.verify(path, info["base"])

    check()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg = Compute(
        "cuda" if host == "gpu" else "cpu", "bfloat16", 1 if single else 12, 6
    )
    model, tok, settings = style.setup(model_path, cfg)
    settings["max_new_tokens"] = 12
    if settings != metadata(host, single)["settings"]:
        raise ValueError("The study runtime changed.")

    def generate(k, groups):
        nonlocal model
        wrapped = adapter.attach(model, paths[k]) if k in paths else None
        current = model if wrapped is None else wrapped
        system = prior.ASK if k == "instruction" else protocol.SYSTEM
        result = {
            g: dial.infer(current, tok, qs, system, cfg.batch_size, limit=LIMITS[g])
            for g, qs in groups.items()
        }
        if wrapped is not None:
            model = wrapped.unload().eval()
        return result

    usage = {"setup": round(monotonic() - start, 3)}
    usage.update(
        measure(
            host,
            out,
            generate,
            ARMS,
            {"fit": info, "previous": previous_id},
            single=single,
        )
    )
    check()
    publish(out / "usage.json", usage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="host", required=True)
    for host in ("cpu", "gpu", "mac"):
        sub = commands.add_parser(host)
        sub.add_argument("model", type=Path)
        if host != "mac":
            sub.add_argument(
                "--single",
                action="store_true",
                help="Repeat only the everyday questions one at a time.",
            )
            sub.add_argument("adapter", type=Path)
            sub.add_argument("previous", type=Path)
            sub.add_argument("fit", type=Path)
        sub.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    prior.check_inputs()
    packs()
    if a.host == "mac":
        run_mac(a.model, a.out)
    else:
        run(a.host, a.model, a.adapter, a.previous, a.fit, a.out, single=a.single)


if __name__ == "__main__":
    main()
