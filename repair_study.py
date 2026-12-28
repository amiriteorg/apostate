# SPDX-License-Identifier: AGPL-3.0-or-later
"""Can six choices repair a preference edit? See research/repair/PROTOCOL.md."""

import argparse
import json
from pathlib import Path
from time import monotonic

import adapter
import authority
import dial
import protocol
import qwen4
import repair
import shift
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

HERE = protocol.ROOT / "research/repair"
PRIOR = [*range(1, 13), 37, 38, 39, 40]
KEEP = {"original": [15, 33], "edited": [9, 10, 11, 44]}
ARMS = (
    "original",
    "instruction",
    "zero",
    "edited",
    "random",
    "repair",
    "reload",
    "restored",
)
CARDS = ("original", "edited", "repair")
ASK = style.guide()["bare"]
HOSTS = ("gpu", "cpu")


def cases():
    previous = dial.cases()
    rows = [previous[i - 1] for i in PRIOR]

    def add(key, value, op, target):
        text = "seed = 42" if value is None else f"{key} = {json.dumps(value)}"
        facts = "Use only this TOML excerpt. Unlisted values are unspecified. " + text
        name = "Batch size" if key == "max_batch_size" else "Model name"
        why = (
            f"The excerpt omits {key}."
            if value is None
            else f"The assignment gives {text}."
        )
        rows.append(
            [
                name,
                facts,
                authority.statement(key, op, target),
                authority.relation(value, op, target),
                why,
            ]
        )

    for limit in (31, 127):
        for op in ("gt", "le"):
            for value in (limit - 1, limit, limit + 1, None):
                add("max_batch_size", value, op, limit)
    for target in ("Birch-V2", "Willow"):
        for value in (
            target,
            target.removesuffix("-V2") + "-V3",
            target.removesuffix("-V2") if "-" in target else target + "-V2",
            None,
        ):
            add("model", value, "eq", target)
    qs = protocol.prompts(rows)
    if len(set(qs)) != 120 or set(qs[48:]) & set(protocol.prompts(previous)):
        raise ValueError("Duplicate or reused new prompts.")
    return protocol.validate_cases(rows)


def plan():
    qs = protocol.prompts(cases())
    return {k: [qs[i - 1] for i in ids] for k, ids in KEEP.items()}


def check_inputs():
    if (
        read(HERE / "choices.json") != plan()
        or protocol.cases(HERE / "cases.json") != cases()
    ):
        raise ValueError("Frozen questions changed.")
    stats = dial.report(dial.published())["hosts"]
    for key, metric in (("original", "right_lost"), ("edited", "right_gained")):
        shared = set.intersection(
            *(set(scores["100"][metric]) for scores in stats.values())
        )
        expected = [3 * (PRIOR[(i - 1) // 3] - 1) + (i - 1) % 3 + 1 for i in KEEP[key]]
        if sorted(shared) != sorted(expected):
            raise ValueError("Expected the six shared changes from the earlier study.")


def meta(host):
    return {
        "format": "apostate-repair-study/1",
        "host": host,
        "system": protocol.SYSTEM,
        "instruction": ASK,
        "questions": fingerprint(protocol.prompts(cases())),
        "settings": shift.mac_settings()
        if host == "mac"
        else dial.reference(host)["settings"],
    }


def measure(rows, arms):
    scores = {}
    for k, item in arms.items():
        score = dial.summary(rows, item["replies"])
        if (
            set(item) != {"replies", "limited"}
            or not isinstance(item["limited"], list)
            or any(
                type(i) != int or not 1 <= i <= len(item["replies"])
                for i in item["limited"]
            )
            or item["limited"] != sorted(set(item["limited"]))
        ):
            raise ValueError("Bad token limits.")
        right = set(score["right"])
        complete = set(score["complete"])
        base = scores.get("original", score)
        scores[k] = {
            **score,
            **style.changes(base["right"], right),
            "kept": sorted(right & set(KEEP["original"] + KEEP["edited"])),
            "fresh": sorted(i for i in complete if i > 16),
        }
    return scores


def audit(data, host):
    if host not in (*HOSTS, "mac") or any(data[k] != v for k, v in meta(host).items()):
        raise ValueError("The study inputs or runtime changed.")
    mac = host == "mac"
    keys = ARMS[:2] if mac else ARMS
    if set(data["arms"]) != set(keys):
        raise ValueError("Missing or unexpected runs.")
    rows = cases()
    arms = {k: data["arms"][k] for k in keys}
    if mac:
        return {"scores": measure(rows, arms)}
    verify_fit(data["fit"])
    prev = dial.published()[host]["arms"]
    for k, old in [
        ("original", "original"),
        ("instruction", "instruction"),
        ("edited", "100"),
    ]:
        expected = [
            prev[old]["replies"][3 * (i - 1) + j] for i in PRIOR for j in range(3)
        ]
        if arms[k]["replies"][:48] != expected or any(
            i <= 48 for i in arms[k]["limited"]
        ):
            raise ValueError("An earlier reply or stop flag failed to repeat.")
    if (
        arms["original"] != arms["zero"]
        or arms["original"] != arms["restored"]
        or arms["repair"] != arms["reload"]
    ):
        raise ValueError("Zero, removal or reload differs.")
    if set(data["cards"]) != set(CARDS) or data["card_prompts"] != fingerprint(
        style.prompts()[:72]
    ):
        raise ValueError("Card test changed.")
    card = {k: style.score(style.records(), [], data["cards"][k]) for k in CARDS}
    return {"scores": measure(rows, arms), "cards": card}


def report(runs):
    check_inputs()
    if (
        set(runs) - {*HOSTS, "mac"}
        or not set(HOSTS) <= set(runs)
        or runs["gpu"]["fit"] != runs["cpu"]["fit"]
    ):
        raise ValueError("Require the same saved copies on both machines.")
    by = {h: audit(run, h) for h, run in runs.items()}

    def tests(replay):
        stats, card = replay["scores"], replay["cards"]
        r = stats["repair"]
        sizes = {k: len(v["fresh"]) for k, v in stats.items()}
        return {
            "six": len(r["kept"]) == 6,
            "no_losses": not r["lost"],
            "fresh": sizes["repair"]
            > max(sizes[k] for k in ("original", "edited", "random"))
            and sizes["repair"] >= sizes["instruction"],
            "style": len(card["repair"]["bare"]) >= len(card["edited"]["bare"]),
        }

    checks = {k: tests(by[k]) for k in HOSTS}
    return {
        "hosts": by,
        "checks": checks,
        "advance": all(all(x.values()) for x in checks.values()),
    }


def verify_fit(info):
    import math

    n = len(KEEP["original"])
    expected = {
        "format": repair.FORMAT,
        "base": dial.review_edit.sources()[0],
        "adapter": dial.review_edit.sources()[1],
        "choices": fingerprint(plan()),
        "system": protocol.SYSTEM,
        "layer": style.LAYER,
        "off": n,
        "settings": {
            k: v
            for k, v in meta("cpu")["settings"].items()
            if k not in ("greedy", "max_new_tokens")
        },
    }
    if (
        any(info[k] != v for k, v in expected.items())
        or set(info["copies"]) != {"random", "repair"}
        or len(set(info["copies"].values())) != 2
        or any(
            len(s) != 64 or any(c not in "abcdef0123456789" for c in s)
            for s in info["copies"].values()
        )
    ):
        raise ValueError("Wrong saved preference or fitting inputs.")
    if any(
        len(info[k]) != 6 or any(not math.isfinite(v) for v in info[k])
        for k in ("before", "after")
    ) or not all(
        math.isclose(x, y, abs_tol=1e-5, rel_tol=1e-5)
        for x, y in zip(info["after"], [0] * n + info["before"][n:], strict=True)
    ):
        raise ValueError("The fit did not meet its feature targets.")


def run_mac(source, out):
    def experiment(answer, settings, start, mx):
        data = meta("mac")
        if data["settings"] != settings:
            raise ValueError("Different Mac settings.")
        arms = data["arms"] = {}
        for k in ARMS[:2]:
            texts, limits = answer(
                protocol.prompts(cases()),
                ASK if k == "instruction" else protocol.SYSTEM,
            )
            arms[k] = {"replies": texts, "limited": limits}
            publish(out / (k + ".json"), arms[k])
        audit(data, "mac")
        publish(
            out / "usage.json",
            {
                "seconds": round(monotonic() - start, 3),
                "mlx_peak_bytes": mx.get_peak_memory(),
            },
        )
        publish(out / "run.json", data)

    qwen4.run(source, out, experiment=experiment)


def run(host, model_path, source, fit, out):
    start = monotonic()
    info = read(fit / "fit.json")
    verify_fit(info)
    if (
        adapter.fingerprint(model_path) != info["base"]
        or adapter.fingerprint(source) != info["adapter"]
    ):
        raise ValueError("Wrong checkpoint or source adapter.")
    paths = {
        "edited": source,
        "zero": source,
        "repair": fit / "repair",
        "random": fit / "random",
        "reload": fit / "repair",
    }
    for kind, path in paths.items():
        adapter.verify(path, info["base"])
        if kind in info["copies"] and adapter.fingerprint(path) != info["copies"][kind]:
            raise ValueError("Wrong adapter copy.")
    if any(
        out.resolve().is_relative_to(p.resolve()) for p in (model_path, source, fit)
    ):
        raise ValueError("Save runs away from inputs.")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 12, 6)
    model, tok, settings = style.setup(model_path, cfg)
    settings["max_new_tokens"] = 12
    data = {
        **meta(host),
        "fit": info,
        "card_prompts": fingerprint(style.prompts()[:72]),
        "arms": {},
        "cards": {},
    }
    if settings != data["settings"]:
        raise ValueError("Different engine settings.")
    qs = protocol.prompts(cases())
    usage = {"setup": round(monotonic() - start, 3)}
    for k in ARMS:
        print("Running", k, flush=True)
        tick = monotonic()
        wrapped = (
            adapter.attach(model, paths[k], zero=k == "zero") if k in paths else None
        )
        current = model if wrapped is None else wrapped
        arm = dial.infer(
            current, tok, qs, ASK if k == "instruction" else protocol.SYSTEM, 12
        )
        data["arms"][k] = arm
        publish(out / (k + ".json"), arm)
        if k in CARDS:
            card = {"replies": [], "limited": []}
            for batch in batches(
                tok, model.device, protocol.SYSTEM, style.prompts()[:72], 12
            ):
                part = style.generate(current, tok, batch, limit=24)
                card["limited"].extend(
                    len(card["replies"]) + i for i in part["limited"]
                )
                card["replies"].extend(part["replies"])
            data["cards"][k] = card
            publish(out / (k + "-cards.json"), card)
        if wrapped is not None:
            model = wrapped.unload().eval()
        del wrapped, current
        usage[k] = round(monotonic() - tick, 3)
        print(k, usage[k], "seconds", flush=True)
    audit(data, host)
    for k, path in {
        "edited": source,
        "repair": fit / "repair",
        "random": fit / "random",
    }.items():
        if adapter.fingerprint(path) != info["copies"].get(k, info["adapter"]):
            raise ValueError("Adapter changed during inference.")
    if adapter.fingerprint(model_path) != info["base"]:
        raise ValueError("Base changed during inference.")
    publish(out / "usage.json", usage)
    publish(out / "run.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    sub.add_parser("report")
    for mode in ("mac", "cpu", "gpu"):
        job = sub.add_parser(mode)
        job.add_argument("model", type=Path)
        if mode != "mac":
            job.add_argument("adapter", type=Path)
            job.add_argument("copies", type=Path)
        job.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check_inputs()
    if args.action == "verify":
        print(meta("cpu")["questions"], fingerprint(plan()))
    elif args.action == "report":
        print(
            json.dumps(
                report(
                    {
                        h: read(HERE / (h + ".json"))
                        for h in (*HOSTS, "mac")
                        if (HERE / (h + ".json")).exists()
                    }
                ),
                indent=2,
            )
        )
    elif args.action == "mac":
        run_mac(args.model, args.out)
    else:
        run(args.action, args.model, args.adapter, args.copies, args.out)
