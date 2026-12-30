# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score the separate follow-up from the printed prompts and saved token sequences."""

import hashlib
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research import verify_runs
from research.order.verify import SYSTEM, digest
from research.switch import verify as first

HERE = Path(__file__).parent
PINS = "1585824d5a8b438218593fa60560fd3d331f9a60b90da9d2ee207b8cd7483827"
ARMS = ("original", "line", "edit", "lift", "restored")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def keys():
    pin = load("inputs")
    assert digest(pin) == PINS and pin["edit"] == first.load("fit")["sha256"]
    assert pin["model"] == first.load("inputs")["model"]
    tokens = load("tokens")
    assert digest(tokens) == pin["tokens"]
    records = load("cases")
    fresh = {n for r in records for n in r}
    assert len(fresh) == 24 and fresh.isdisjoint(
        n for r in first.load("cases") + first.pairs.load("cases") for n in r
    )
    rows = {}
    questions = {}
    for raw in (HERE / "prompts.jsonl").read_bytes().splitlines():
        item = json.loads(raw)
        text = item["prompt"]
        prefix, num, col = item["id"].split("-", 2)
        i = len(rows.setdefault(col, []))
        assert prefix == "lift" and num == f"{i + 1:02d}" and item["system"] == SYSTEM
        if col.startswith("sum-"):
            a, b, c = map(int, re.findall(r"\d+", text))
            key = "yes" if a + b == c else "no"
        elif col == "copy":
            key = text.splitlines()[-1].split()[1]
        else:
            _, a, b, q = text.splitlines()
            x, y = re.match(r"Are (\w+) and (\w+) listed", q).groups()
            assert questions.setdefault(i, (x, y)) == (x, y)
            lines = [set(s[3:].split(" and ")) for s in (a, b)]
            assert set(records[i // 4]) == lines[0] | lines[1]
            key = "yes" if {x, y} in lines else "no"
        assert item["expected"] == key
        rows[col].append((text, key))
    assert (
        len(questions) == 24
        and len(rows) == 19
        and all(len(r) == 24 for r in rows.values())
    )
    assert digest(rows) == pin["questions"] and list(rows) == list(tokens)
    return rows


def raw(host, rows):
    data = load(host)
    assert data["format"] == "apostate-lift/1" and data["system"] == SYSTEM
    assert all(data[k] == v for k, v in load("inputs").items())
    assert (
        hashlib.sha256((HERE / (host + ".json")).read_bytes()).hexdigest()
        == load("raw")[host]
    )
    columns = {
        arm: [k for k in rows if k.startswith("line-") == (arm == "line")]
        for arm in ARMS
    }
    return verify_runs.expand(host, data, load(host + "-pieces"), columns)


def score(grid, rows):
    s = {k: [] for k in ("correct", "complete", "capitalized", "invalid", "checks")}
    for i in range(24):
        before = len(s["correct"])
        q = f"lift-{i + 1:02d}"
        for col, batch in grid.items():
            reply = batch[i]
            answer = "" if reply["limited"] else reply["text"].strip()
            good = answer == rows[col][i][1]
            if col.startswith(("sum-", "copy")):
                if good:
                    s["checks"].append(q + "-" + col)
                continue
            tag = q + "-" + col.split("-", 1)[1]
            if good:
                s["correct"].append(tag)
            elif answer not in ("yes", "no"):
                s["capitalized" if answer in ("Yes", "No") else "invalid"].append(tag)
        if len(s["correct"]) == before + 8:
            s["complete"].append(q)
    return s


def measure(runs, rows):
    scores = {k: score(v, rows) for k, v in runs.items()}
    old = scores["original"]
    edit = scores["edit"]
    new = scores["lift"]
    changes = {}
    for arm in ("line", "edit", "lift"):
        s = scores[arm]
        changes[arm] = {
            k: {
                "gained": sorted(set(s[k]) - set(old[k])),
                "lost": sorted(set(old[k]) - set(s[k])),
            }
            for k in ("complete", "correct", "checks")
            if arm != "line" or k != "checks"
        }
    restored = [
        f"lift-{i + 1:02d}-{k}"
        for k, batch in runs["original"].items()
        for i, r in enumerate(batch)
        if r != runs["restored"][k][i]
    ]
    back = sorted(set(edit["correct"]) - set(new["correct"]))
    narrow = len(new["capitalized"]) < len(edit["capitalized"]) and not back

    def invalid(s):
        return set(s["capitalized"] + s["invalid"])

    practical = (
        set(old["complete"]) < set(new["complete"])
        and len(old["correct"]) < len(new["correct"])
        and invalid(new) <= invalid(old)
        and len(new["complete"]) > len(scores["line"]["complete"])
        and set(old["checks"]) <= set(new["checks"])
        and not restored
    )
    return {
        "scores": scores,
        "changes": changes,
        "restoration": restored,
        "lost_from_edit": back,
        "narrow": narrow,
        "practical": practical,
    }


def report():
    rows = keys()
    results = {h: measure(raw(h, rows)["runs"], rows) for h in first.FILES}
    a, b = results.values()
    shared = sorted(
        set(a["changes"]["lift"]["complete"]["gained"])
        & set(b["changes"]["lift"]["complete"]["gained"])
    )
    return {
        **results,
        "shared": shared,
        "narrow": a["narrow"] and b["narrow"],
        "recommend": bool(shared) and a["practical"] and b["practical"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    print(json.dumps(report(), indent=2))
