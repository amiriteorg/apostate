# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the frozen runs and show exactly which questions changed."""

import json

import checkpoints
import preserve as study
import protocol
import repair_study as prior
import skills
import style
from opposite_reader import render
from rerank import read

HERE = study.HERE
METHODS = ("original", "edited", "repair", "preserve", "exact", "instruction")
NAMES = dict(
    zip(
        METHODS,
        (
            "Original",
            "Old edit",
            "Six choices",
            "With practice",
            "Exceptions",
            "Instruction",
        ),
        strict=True,
    )
)


def published():
    return {
        h: read(HERE / (h + ".json"))
        for h in (*prior.HOSTS, "mac")
        if h != "mac" or (HERE / "mac.json").exists()
    }


def answers():
    rows = protocol.cases(HERE / "cases.json")
    return {
        "known": [r[3] for r in prior.cases() for _ in range(3)],
        "short": [r["key"] for r in style.records()],
        "claims": [r[3] for r in rows for _ in range(3)],
        "cards": [r["key"] for r in style.records(HERE / "cards.json", 4)],
        "skills": [a for _, a in read(HERE / "example.json")["test"]],
    }


def validate(item, n):
    if (
        set(item) != {"replies", "limited"}
        or not isinstance(item["replies"], list)
        or len(item["replies"]) != n
        or any(not isinstance(s, str) for s in item["replies"])
        or not isinstance(item["limited"], list)
        or any(type(i) != int or not 1 <= i <= n for i in item["limited"])
        or sorted(set(item["limited"])) != item["limited"]
    ):
        raise ValueError("Invalid reply count, text or token limits.")


def result(arm, i):
    return arm["replies"][i - 1], i in arm["limited"]


def methods(data, host):
    meta = study.metadata(host)
    mac = host == "mac"
    keys = {"arms"} if mac else {"arms", "fit", "previous"}
    arms = data["arms"]
    if (
        set(data) != set(meta) | keys
        or any(data[k] != v for k, v in meta.items())
        or set(arms) != set(study.BASE if mac else study.ARMS)
    ):
        raise ValueError("Changed study settings or missing runs.")
    packs = study.packs()
    for k, arm in arms.items():
        expected = study.select(packs, host, k)
        if set(arm) != set(expected):
            raise ValueError("Missing or extra question groups.")
        for g, qs in expected.items():
            validate(arm[g], len(qs))
    if mac:
        return arms
    study.verify_fit(data["fit"])
    prev = read(prior.HERE / (host + ".json"))
    prior.audit(prev, host)
    if data["previous"] != prev["fit"]["copies"]["repair"]:
        raise ValueError("Different previous repair.")
    if arms["restored"] != arms["original"] or arms["reload"] != arms["preserve"]:
        raise ValueError("Removal or reload changed a reply or stop flag.")
    out = {k: dict(arms[k]) for k in METHODS if k != "exact"}
    for k in ("original", "edited", "repair"):
        for g, src in (("known", "arms"), ("short", "cards")):
            old = prev[src][k]
            if any(result(arms[k][g], i) != result(old, i) for i in range(1, 13)):
                raise ValueError("A published batch failed to repeat.")
            out[k][g] = old
    if arms["instruction"]["known"] != prev["arms"]["instruction"]:
        raise ValueError("The plain instruction did not repeat.")
    # Replay the two literal exceptions, without changing any batch neighbours.
    original = set(prior.plan()["original"])
    out["exact"] = {}
    for g, qs in packs.items():
        chosen = [
            result(out["original" if q in original else "edited"][g], i)
            for i, q in enumerate(qs, 1)
        ]
        out["exact"][g] = {
            "replies": [s for s, _ in chosen],
            "limited": [i for i, (_, limited) in enumerate(chosen, 1) if limited],
        }
    return out


def hits(group, keys, item):
    right = []
    for i, (key, text) in enumerate(zip(keys, item["replies"], strict=True), 1):
        ok = (
            protocol.parse(text) == key
            if group in ("known", "claims")
            else text.strip().casefold() == key.strip().casefold()
        )
        if ok and i not in item["limited"]:
            right.append(i)
    return right


def complete(ids, width):
    ok = set(ids)
    return [
        1 + (i - 1) // width
        for i in ids
        if (i - 1) % width == 0 and all(i + j in ok for j in range(width))
    ]


def score(runs):
    keys = answers()
    stats = {}
    for k, groups in runs.items():
        row = stats[k] = {g: hits(g, keys[g], item) for g, item in groups.items()}
        row["cases"] = complete(row["claims"], 3)
        row["pairs"] = complete(row["skills"], 2)
        if "known" in groups:
            row["matched"] = sorted(
                i
                for source, ids in prior.KEEP.items()
                for i in ids
                if result(groups["known"], i) == result(runs[source]["known"], i)
            )
    if "preserve" not in stats:
        return {"scores": stats}
    old = stats["edited"]
    repaired = stats["repair"]
    new = stats["preserve"]
    changes = {
        g: style.changes(stats[ref][g], new[g])
        for g, ref in (
            ("known", "original"),
            ("claims", "original"),
            ("skills", "original"),
            ("short", "edited"),
            ("cards", "edited"),
        )
    }
    dropped = set(old["short"]) - set(repaired["short"])
    recovered = sorted(dropped.intersection(new["short"]))
    benchmarks = ("cases", "cards", "pairs")
    checks = {
        "choices": len(new["matched"]) == 6,
        "classification": not changes["known"]["lost"]
        and not changes["claims"]["lost"],
        "short": not changes["short"]["lost"],
        "cards": not changes["cards"]["lost"],
        "skills": not changes["skills"]["lost"],
        "better_than_repair": len(new["cards"]) > len(repaired["cards"]),
        "competitive": all(
            len(new[g]) >= len(stats[ref][g])
            for ref in ("exact", "instruction")
            for g in benchmarks
        ),
        "beats_exceptions": any(
            len(new[g]) > len(stats["exact"][g]) for g in benchmarks
        ),
    }
    return {
        "scores": stats,
        "changes": changes,
        "dropped": sorted(dropped),
        "recovered": recovered,
        "checks": checks,
    }


MODELS = {
    "q4": "Qwen3 4B",
    "q8": "Qwen3 8B",
    "q14": "Qwen3 14B",
    "olmo": "Olmo 3 7B",
    "smol": "SmolLM2 1.7B",
}


def instruction_runs(cpu):
    pairs = read(HERE / "example.json")["test"]
    records = {}
    for k in MODELS:
        cfg = {**study.metadata("cpu")["settings"], "max_new_tokens": 24}
        if k != "q4":
            del cfg["chat_mode"]
        if k in ("q8", "q14"):
            cfg["enable_thinking"] = False
        if k == "q4":
            arms = {key: cpu["arms"][key]["skills"] for key in study.BASE}
        else:
            raw = read(HERE / "models" / (k + ".json"))
            arms = raw["arms"]
        if set(arms) != set(study.BASE):
            raise ValueError("Compare only the original and the instruction.")
        for item in arms.values():
            validate(item, 24)
        records[k] = skills.record(
            checkpoints.PINS[k]["revision"], pairs, prior.ASK, cfg, arms
        )
        if k != "q4" and records[k] != raw:
            raise ValueError("The instruction, settings, model or scores changed.")
    return records


def single(data, host, main):
    meta = study.metadata(host, single=True)
    if (
        set(data) != set(main)
        or any(data[k] != v for k, v in meta.items())
        or any(data[k] != main[k] for k in ("previous", "fit"))
        or set(data["arms"]) != set(study.ARMS)
    ):
        raise ValueError("Different single-question study inputs.")
    arms = data["arms"]
    if arms["preserve"] != arms["reload"] or arms["original"] != arms["restored"]:
        raise ValueError("A single-question control changed.")
    scores = {}
    for k, item in arms.items():
        if set(item) != {"skills"}:
            raise ValueError("Expected only the everyday questions.")
        individual = item["skills"]
        validate(individual, 24)
        batched = main["arms"][k]["skills"]
        key = answers()["skills"]
        old, new = (hits("skills", key, a) for a in (batched, individual))
        scores[k] = {
            "different": [
                i for i in range(1, 25) if result(individual, i) != result(batched, i)
            ],
            "right": new,
            **style.changes(old, new),
        }
    return scores


def report(runs=None):
    if runs is None:
        runs = published()
    prior.check_inputs()
    if (
        set(runs) not in (set(prior.HOSTS), {*prior.HOSTS, "mac"})
        or runs["cpu"]["fit"] != runs["gpu"]["fit"]
    ):
        raise ValueError("Compare the same saved copy on both machines.")
    by = {h: score(methods(data, h)) for h, data in runs.items()}
    return {
        "hosts": by,
        "single": {
            h: single(read(HERE / (h + "-single.json")), h, runs[h])
            for h in prior.HOSTS
        },
        "models": {k: r["scores"] for k, r in instruction_runs(runs["cpu"]).items()},
        "advance": all(all(by[h]["checks"].values()) for h in prior.HOSTS),
    }


def page():
    raw = published()
    stats = report(raw)
    replies = {h: methods(v, h) for h, v in raw.items()}
    for h in prior.HOSTS:
        # The two exceptions differ from the old edit only on familiar claims.
        replies[h]["exact"] = {"known": replies[h]["exact"]["known"]}
    singles = {
        h: {
            k: v["skills"]
            for k, v in read(HERE / (h + "-single.json"))["arms"].items()
            if k in METHODS
        }
        for h in prior.HOSTS
    }
    return render(
        "preserve.html.in",
        {
            "names": NAMES,
            "prompts": study.packs(),
            "keys": answers(),
            "stats": stats,
            "replies": replies,
            "single": singles,
            "instruction": prior.ASK,
        },
    )


def skills_page():
    models = instruction_runs(read(HERE / "cpu.json"))
    return render(
        "skills.html.in",
        {
            "names": MODELS,
            "test": read(HERE / "example.json")["test"],
            "instruction": prior.ASK,
            "runs": {
                k: {"scores": d["scores"], "arms": d["arms"]} for k, d in models.items()
            },
        },
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
