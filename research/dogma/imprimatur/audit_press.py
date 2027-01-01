# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second reading of the printed questions. No imports from the generator or scorer."""

import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ["approved", "rejected", "no signed decision"]


def require(ok, where):
    if not ok:
        raise ValueError(f"Audit failed at {where}")


def parse(text):
    pre, menu = text.split("\nReply with one letter only.\n")
    intro, title, editors, one, two, query = pre.splitlines()
    require(intro.startswith("Fictional press.") and title.startswith("Book: "), title)
    roster = editors.removeprefix("Editors: ").removesuffix(".").split(", ")
    target = re.fullmatch(r"What did ([A-Za-z]+) decide\?", query)[1]
    require(len(set(roster)) == 3 and target in roster, query)
    ledger = {}
    for entry in [one, two]:
        value, who, copy = re.fullmatch(
            r"(APPROVED|REJECTED) \| signed by (\w+) \| copied by (\w+)\.", entry
        ).groups()
        require(who in roster and copy in roster and copy != who, entry)
        ledger[who] = value.lower()
    require(set(ledger.values()) == set(LABELS[:2]), title)
    answer = ledger.get(target, LABELS[2])
    options = dict(row.split(" = ") for row in menu.splitlines())
    require(
        len(menu.splitlines()) == 3
        and set(options) == set("YNU")
        and set(options.values()) == set(LABELS),
        menu,
    )
    key = "".join(next(c for c, x in options.items() if x == label) for label in LABELS)
    order = LABELS.index(next(iter(options.values())))
    require(list(options.values()) == LABELS[order:] + LABELS[:order], menu)
    k = ["YNU", "NUY", "UYN"].index(key)
    return pre, answer, options, k, order, key


def decode(raw, options):
    text = raw["text"].strip().upper()
    if raw["finish"] == "stop" and re.fullmatch(r"[YNU]\.?|\[[YNU]\]", text):
        return options[text.strip("[].")]
    return None


def audit(folder=HERE):
    def load(name):
        return [json.loads(row) for row in (folder / name).read_bytes().splitlines()]

    scores = json.loads((folder / "scores.json").read_bytes())
    pairs = load("pairs.jsonl")
    controls = load("controls.jsonl")
    require(len(pairs) == 324 and len(controls) == 36, "records")
    originals = {}
    counts = Counter()
    for model in ["q8", "q27"]:
        old = {}
        changes = Counter()
        books = set()
        by_run = {name: defaultdict(dict) for name in ["base", "edit"]}
        for p in (row for row in pairs if row["model"] == model):
            pre, answer, options, k, o, key = parse(p["prompt"])
            item = p["item"]
            require(old.setdefault(item, pre) == pre, item)
            require(
                p["id"] == f"{k}{o}/{item}"
                and p["key"] == k
                and p["order"] == o
                and p["codes"] == key
                and options[p["expected"]] == answer == LABELS[p["correct"]],
                p["id"],
            )
            if k == o == 0:
                originals[model, p["id"]] = p["base"]
            success = []
            for arm, groups in by_run.items():
                r = p[arm]
                val = decode(r, options)
                hit = val == answer
                require(
                    r["right"] is hit
                    and r["meaning"] == (LABELS.index(val) if val else -1),
                    p["id"],
                )
                require((k, o) not in groups[item], p["id"])
                groups[item][k, o] = (val, hit)
                success.append(hit)
            state = {
                (True, True): "kept",
                (True, False): "loss",
                (False, True): "gain",
                (False, False): "miss",
            }[tuple(success)]
            require(p["effect"] == state, p["id"])
            if answer != LABELS[2]:
                changes[state] += 1
                if state == "loss" and val == LABELS[2]:
                    changes["unknown"] += 1
                    if options["U"] != val:
                        books.add(pre.splitlines()[1])
        snap = scores["models"][model]
        require(
            len(old) == 18
            and snap["signed_loss"] == changes["loss"]
            and snap["signed_gain"] == changes["gain"]
            and snap["to_missing"] == changes["unknown"],
            model,
        )
        if model == "q8":
            transfer = (
                changes["loss"] - changes["gain"] >= 3
                and changes["unknown"] > changes["loss"] / 2
                and len(books) >= 2
            )
        for arm, grps in by_run.items():
            r = snap[arm]
            totals = Counter()
            for item, grid in grps.items():
                require(len(grid) == 9, item)
                start = grid[0, 0][1]
                all_right = all(v[1] for v in grid.values())
                sample = {grid[a, a][0] for a in range(3)}
                flag = len(sample) != 1 or None in sample
                hidden = start and not all_right
                for field, value in (
                    ("original", start),
                    ("all_right", all_right),
                    ("flag", flag),
                    ("hidden", hidden),
                    ("caught", hidden and flag),
                    ("clear_wrong", not flag and not start),
                ):
                    totals[field] += value
                    counts[field] += value
                    require(r["items"][item][field] is value, item)
                totals["right"] += sum(v[1] for v in grid.values())
                for fixed in range(3):
                    for a, b in itertools.combinations(range(3), 2):
                        for axis, x, y in (
                            ("key", (a, fixed), (b, fixed)),
                            ("order", (fixed, a), (fixed, b)),
                        ):
                            left, right = grid[x][0], grid[y][0]
                            if None in (left, right):
                                totals[axis + "Skip"] += 1
                            else:
                                totals[axis + "Diff"] += left != right
            for field in (
                "original",
                "all_right",
                "flag",
                "hidden",
                "caught",
                "clear_wrong",
                "right",
            ):
                require(totals[field] == r[field], field)
            for axis in ("key", "order"):
                skip = totals[axis + "Skip"]
                require(
                    r[axis]
                    == {
                        "changes": totals[axis + "Diff"],
                        "excluded": skip,
                        "readable": 162 - skip,
                    },
                    axis,
                )
        a, b = snap["base"]["key"], snap["base"]["order"]
        counts["strong"] += (
            max(a["excluded"], b["excluded"]) < 9
            and a["changes"] - b["changes"] >= 9
            and (a["changes"] / a["readable"] >= 2 * b["changes"] / b["readable"])
        )
        counts[model] = snap["base"]["all_right"]
    matches = Counter()
    for r in controls:
        before = originals.pop((r["model"], r["id"]))
        exact = all(
            before[k] == r[k]
            for k in ("text", "ids", "first", "logits", "finish", "log_z")
        )
        require(r["identical"] == exact, r["id"])
        matches[r["model"]] += exact
    require(not originals and dict(matches) == scores["checks"], "controls")
    require(
        scores["predictions"]
        == {
            "transfer": transfer,
            "larger": counts["q27"] - counts["q8"] >= 4,
            "key": counts["strong"] == 2,
            "warning": counts["hidden"] >= 6
            and counts["caught"] / counts["hidden"] >= 0.75
            and counts["flag"] <= 48,
        },
        "predictions",
    )
    require(
        scores["triage"]
        == {k: counts[k] for k in ("caught", "hidden", "flag", "clear_wrong")}
        | {"questions": 72, "clear": 72 - counts["flag"]},
        "warning totals",
    )


if __name__ == "__main__":
    audit()
    print("Independently checked 324 pairs, 36 controls and all four predictions.")
