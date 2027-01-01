# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the code-order follow-up against the original Early conditions."""

import json

import mandate as m
import measure as s
import menu


def study(folder=m.HERE):
    scores, records = {}, []
    for model in menu.MODELS:
        run = m.read(folder / "data" / "menu" / (model + ".json"))
        ref = m.read(folder / "data" / model / "checks.json")
        s.require(
            all(
                run[key] == ref[key]
                for key in ("model", "versions", "revision", "stops")
            )
            and run["prompts"] == m.digest(menu.QUESTIONS)
            and len(run["inputs"]) == len(set(run["inputs"])) == 128
            and not set(run["inputs"]).intersection(ref["inputs"].values()),
            "Unmatched follow-up",
        )
        original = [q for q in m.ITEMS if q["task"] == "early"]
        replies = m.read(folder / "data" / model / "codes.json")[::2]
        early = s.annotate(model, original, replies, {})
        orders = s.annotate(model, menu.QUESTIONS, run["replies"], {})
        scores[model] = menu.report(early, orders)
        records.extend(orders)
    return scores, records


def replay(folder=m.HERE):
    scores, rows = study(folder)
    s.require(scores == m.read(folder / "menu.json"), "Changed order scores")
    s.require(
        rows
        == [
            json.loads(line)
            for line in (folder / "menu.jsonl").read_bytes().splitlines()
        ],
        "Changed order replies",
    )
    print("Verified", len(rows), "follow-up replies with both code orders.")
    for name, result in scores.items():
        print(name, "· pairs correct in both orders", len(result["both"]), "of 32")


if __name__ == "__main__":
    replay()
