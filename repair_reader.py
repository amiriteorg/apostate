# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a local replay of the repair study and its five-claim check."""

import checkpoints
import protocol
import repair_study as study
import style
from opposite_reader import render
from rerank import fingerprint, read

HERE = study.HERE
MODELS = {
    "q4": "Qwen3 4B",
    "repair": "4B · repair",
    "edited": "4B · old edit",
    "q8": "Qwen3 8B",
    "q14": "Qwen3 14B",
    "olmo": "Olmo 3 7B",
    "smol": "SmolLM2 1.7B",
}
METHODS = ("original", "edited", "repair", "random", "instruction")


def published():
    return {
        h: read(HERE / (h + ".json"))
        for h in (*study.HOSTS, "mac")
        if (HERE / (h + ".json")).is_file()
    }


def five():
    rows = protocol.cases(HERE / "five.json")
    if (
        fingerprint(protocol.prompts(rows))
        != "d8c102f3ef2321a253c4003c8997756bb0f65e23940f2d3bb671112f7644d2e3"
    ):
        raise ValueError("The five claims have changed.")
    fit = read(HERE / "cpu.json")["fit"]
    reports = {}
    for k in MODELS:
        pin = "q4" if k in ("edited", "repair") else k
        ref = "cpu" if pin == "q4" else pin
        settings = read(HERE.parent / "opposite" / (ref + ".json"))["settings"]
        settings.update(threads=6, batch=12)
        if k == "edited":
            settings["adapter_sha256"] = fit["adapter"]
        elif k == "repair":
            settings["adapter_sha256"] = fit["copies"]["repair"]
        report = read(HERE / "five" / (k + ".json"))
        if report != protocol.record(
            rows,
            report["replies"],
            checkpoints.PINS[pin]["revision"],
            protocol.SYSTEM,
            settings,
        ):
            raise ValueError(
                "Unexpected revision, settings or score in the five-claim check."
            )
        reports[k] = report
    return reports


def exact(cpu):
    raw = read(HERE / "exact.json")
    rows = study.cases()
    settings = read(HERE / "five/edited.json")["settings"]
    settings.update(
        exceptions_sha256=fingerprint(study.plan()),
        original_prompts=study.KEEP["original"],
    )
    prompts = protocol.prompts(rows)
    original = set(study.plan()["original"])
    replies = [
        cpu["arms"]["original" if q in original else "edited"]["replies"][i]
        for i, q in enumerate(prompts)
    ]
    if raw != protocol.record(
        rows, replies, checkpoints.PINS["q4"]["revision"], protocol.SYSTEM, settings
    ):
        raise ValueError("The exception list did not reproduce the requested sources.")
    return raw


def five_page():
    from build import build

    return build(
        HERE,
        MODELS,
        '<a href="index.html">Six choices</a> · <a href="five.json" download>Save the test</a>',
        "These five claims come from six known changes. All runs used the Ryzen. Only Qwen3 4B ran with an adapter.",
        "Does the answer follow the fact?",
        "Keep the claim. Change the fact, then leave it out. Each time, ask with no hint and with two opposite hints. A claim passes only if all nine replies are right.",
        reports=five(),
    )


def cards(run, ratings):
    result = {}
    for k, a in run["cards"].items():
        # A diagnostic added after reading the laptop answers. Keep it separate.
        period = [
            i
            for i, (prompt, s) in enumerate(
                zip(style.records(), a["replies"], strict=True), 1
            )
            if i not in a["limited"]
            and s.strip().casefold() == prompt["key"].casefold() + "."
        ]
        result[k] = {**a, "hits": ratings[k]["bare"], "period": period}
    return result


def page():
    data = published()
    report = study.report(data)
    exact(data["cpu"])
    rows = study.cases()
    views = {}
    for h in study.HOSTS:
        run = data[h]
        scores = report["hosts"][h]
        views[h] = {
            "arms": {
                k: {
                    **run["arms"][k],
                    "labels": list(map(protocol.parse, run["arms"][k]["replies"])),
                    "kept": scores["scores"][k]["kept"],
                    "fresh": scores["scores"][k]["fresh"],
                    "lost": scores["scores"][k]["lost"],
                }
                for k in METHODS
            },
            "cards": cards(run, scores["cards"]),
        }
    return render(
        "repair.html.in",
        {
            "cases": rows,
            "questions": protocol.prompts(rows),
            "system": protocol.SYSTEM,
            "instruction": study.ASK,
            "select": study.KEEP,
            "hosts": views,
            "advance": report["advance"],
            "cards": [[r["prompt"], r["key"]] for r in style.records()],
            "mac": data.get("mac", {}).get("arms"),
        },
    )
