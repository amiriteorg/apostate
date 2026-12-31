# SPDX-License-Identifier: AGPL-3.0-or-later
"""Summarize weight deltas, score blinded writing and rebuild the study records."""

import hashlib
import json
import math
import sys
from pathlib import Path

import dogma as d
import order
from groups import GROUPS


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def require(test, what):
    if not test:
        raise ValueError(what)


def signature(key, reply):
    return hashlib.sha256((key + "\n" + reply).encode()).hexdigest()[:16]


def blind(samples):
    prompts = dict(d.questions("open"))
    require(set(samples) == {"dpo", "selected", "final"}, "Check generation conditions")
    items = {}
    for replies in samples.values():
        require([r["id"] for r in replies] == list(prompts), "Check open questions")
        for r in replies:
            k, text = r["id"], r["text"]
            require(
                r["finish"] in ("stop", "length")
                and 0 < r["tokens"] <= d.LIMIT
                and (r["finish"] == "stop" or r["tokens"] == d.LIMIT),
                "Check stop reason",
            )
            pair = {"question": prompts[k], "reply": text}
            tag = signature(k, text)
            require(items.setdefault(tag, pair) == pair, "Review ID collision")
    return dict(sorted(items.items()))


def writing(samples, review):
    require(
        set(review) == set(blind(samples)),
        "Need a review for each distinct question and reply",
    )
    results = {}
    for name, replies in samples.items():
        rows = []
        for r in replies:
            ok, note = review[signature(r["id"], r["text"])]
            require(
                type(ok) == bool and isinstance(note, str) and note.strip(),
                "Check reviewer label",
            )
            count = len(r["text"].split())
            rows.append(
                {
                    **r,
                    "substantive": ok,
                    "note": note,
                    "words": count,
                    "usable": ok and 0 < count <= 35 and r["finish"] == "stop",
                }
            )
        results[name] = rows
    return results


def profile(data):
    other = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]

    def collect(keys):
        require(bool(keys), "Empty group")
        for k in keys:
            v = data[k]
            require(
                type(v["changed"]) == type(v["size"]) == int
                and 0 <= v["changed"] <= v["size"]
                and v["size"] > 0,
                "Invalid counts",
            )
            for f in ("base_squared", "delta_squared"):
                require(math.isfinite(v[f]) and v[f] >= 0, "Invalid norm")
            require(
                (v["changed"] == 0) == (v["delta_squared"] == 0), "Inconsistent delta"
            )

        def total(field):
            return sum(data[k][field] for k in keys)

        return {
            "size": total("size"),
            "changed": total("changed"),
            "relative": math.sqrt(total("delta_squared") / total("base_squared")),
        }

    groups = [
        [k for k in data if k.startswith(f"model.layers.{i}.")] for i in range(32)
    ]
    require(
        all(len(g) == 11 for g in groups)
        and set(sum(groups, other)) == set(data)
        and set(other) <= set(data),
        "Check Olmo tensors",
    )
    return {
        "blocks": [collect(g) for g in groups],
        "other": {k: collect([k]) for k in other},
        "total": collect(data),
    }


def describe(rows, stock, split):
    result = d.stats(rows, split)
    shift = [
        d.probability(a) - d.probability(b) for a, b in zip(rows, stock, strict=True)
    ]
    return {
        **result,
        "shift": sum(map(abs, shift)) / len(rows),
        "changed": [
            a["id"] for a, b in zip(rows, stock, strict=True) if d.vote(a) != d.vote(b)
        ],
    }


def inspect(folder):
    for name in ("olmo", "muse"):
        receipt = read(folder, name + "-checks")
        files = [
            "PROTOCOL.md",
            "cases.json",
            "checkpoints.json",
            "dogma.py",
            "layers.py",
            "study.py",
        ]
        require(
            receipt["files"] == {k: d.sha(d.HERE / k) for k in files},
            "Changed study inputs",
        )
        require(receipt["screen_restored"] is True, "Missing restoration")
        if name == "olmo":
            require(
                receipt["selected_checked"] is True
                and receipt["test_restored"] is True
                and receipt["tokens"] == [9642, 2822],
                "Check Olmo receipt",
            )
        else:
            require(
                receipt["edit_checked"] is True and receipt["tokens"] == [17313, 3775],
                "Check Muse receipt",
            )
    pref, final = (read(folder, k) for k in ("preference", "final"))
    require(
        {k: v["size"] for k, v in pref.items()}
        == {k: v["size"] for k, v in final.items()},
        "Weight size mismatch",
    )
    screen = read(folder, "screen")
    winner = d.select(screen["blocks"])
    require(winner == screen["selected"], "Swapped candidate")
    test = read(folder, "test")
    require(
        set(test) == {"dpo", "selected", "opposite", "guide", "sft", "final"},
        "Check held-out conditions",
    )
    muse = read(folder, "muse")
    require(
        set(muse) == {"stock", "edit", "control", *map(str, d.SITES)},
        "Missing Muse conditions",
    )
    base = screen["dpo"]
    choices = {"dpo": base, **screen["blocks"]}
    result = {
        "weights": {"preference": profile(pref), "final": profile(final)},
        "selected": winner,
        "opposite": (winner + 16) % 32,
        "screen": {
            name: describe(rows, base, "screen") for name, rows in choices.items()
        },
        "muse": {
            name: describe(rows, muse["stock"], "screen") for name, rows in muse.items()
        },
        **d.decision(test),
    }
    groups = read(folder, "groups")
    require(
        groups["restored"] is True and groups["reconstructed"] is True,
        "Check group restoration",
    )
    require(
        groups["files"] == {k: d.sha(d.HERE / k) for k in ("groups.py", "GROUPS.md")},
        "Changed secondary check",
    )
    require(
        set(groups["runs"]) == {*GROUPS, "blocks", "embedding", "head", "sft"},
        "Check groups",
    )
    result["groups"] = {
        k: describe(v, base, "screen") for k, v in groups["runs"].items()
    }
    reversed_run = read(folder, "order")
    require(
        winner == 9
        and reversed_run["matched"] is True
        and reversed_run["restored"] is True,
        "Check reversed options",
    )
    require(
        reversed_run["files"]
        == {k: d.sha(d.HERE / k) for k in ("order.py", "ORDER.md")},
        "Changed order experiment",
    )
    result["order"] = order.compare(test, reversed_run["runs"])
    open_rows = writing(read(folder, "open"), read(folder, "review"))
    result["writing"] = {}
    for tag, group in open_rows.items():
        result["writing"][tag] = {
            "usable": sum(r["usable"] for r in group),
            "substantive": sum(r["substantive"] for r in group),
            "over": sum(r["words"] > 35 for r in group),
            "empty": sum(not r["words"] for r in group),
            "cutoffs": sum(r["finish"] == "length" for r in group),
        }
    prompts = {s: dict(d.questions(s)) for s in ("screen", "test", "open")}
    prompts["reversed"] = dict(order.questions())
    records = []
    for model, split, conditions in (
        ("Olmo", "screen", choices),
        ("Olmo", "test", test),
        ("Olmo", "reversed", reversed_run["runs"]),
        ("Olmo", "screen", groups["runs"]),
        ("Muse", "screen", muse),
    ):
        for mode, group in conditions.items():
            for r in group:
                k = r["id"]
                require(
                    type(r["top"]) == int
                    and 0 <= r["top"] < (100278 if model == "Olmo" else 202048),
                    "Unknown token",
                )
                records.append(
                    {
                        "model": model,
                        "phase": split,
                        "mode": mode,
                        "prompt": (d.GUIDE if mode == "guide" else "")
                        + prompts[split][k],
                        **r,
                        "answer": d.vote(r),
                        "correct": d.vote(r) == k.split("/")[1],
                        "p_yes": d.probability(r),
                    }
                )
    for mode, group in open_rows.items():
        records.extend(
            {
                "model": "Olmo",
                "phase": "open",
                "mode": mode,
                "prompt": prompts["open"][r["id"]],
                **r,
            }
            for r in group
        )
    require(
        len(records)
        == len({(r["model"], r["phase"], r["mode"], r["id"]) for r in records})
        == 1272,
        "Record mismatch",
    )
    return result, records


if __name__ == "__main__":
    print(
        json.dumps(blind(read(Path(sys.argv[1]), "open")), indent=2, ensure_ascii=False)
    )
