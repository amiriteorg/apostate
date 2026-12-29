# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independently recount the registered one-call study with the standard library."""

import hashlib
import json
import re
import sys
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).parent
VIEW = ("first", "second", "pair", "reverse", "both", "back")
NAMES = [v + "-" + k for v in VIEW for k in "ABC"]
KEYS = ("YES", "NO", "UNKNOWN")
METHODS = ("direct", "follow", "once")
SOURCE = "4ee48d11e609ed5788e79aaef07bc887ef259c08b0bb2b5b7d8bc932e843ce8e"
CASES = "3b6576ab04341b4935acdc76f7b85a0e47e1ec52e090b8407eb4d6256ce3bb8b"
QUESTIONS = "1fd538d27e2d7ec431621da7f057314fc287f9f6630acbf71f2bcc3b8c1161e5"
PINS = "9c665deb7f31e4251c6d64dd7ceb1ec6cb0af2922ad5df8745d899a6e3f12c74"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def keys():
    source = load("claims")
    assert digest(source) == SOURCE
    return claim_keys(source)


def claim_keys(source):
    """Independently evaluate the original and +20 versions of 18 claims."""
    assert len(source) == 18
    result = {}
    for i, c in enumerate(source, 1):
        for add in (0, 20):
            lo, hi = ([x + add for x in c["limits"]] + [0, 0])[:2]
            valid = {
                n
                for n in range(2 + add, 10 + add)
                if {
                    "above": n > lo,
                    "below": n < lo,
                    "inside": lo <= n <= hi,
                    "outside": n < lo or n > hi,
                    "odd": n % 2 == 1,
                    "even": n % 2 == 0,
                }[c["rule"]]
            }
            for k, values in c["options"].items():
                words = ["YES" if n + add in valid else "NO" for n in values]
                key = ["NO", "UNKNOWN", "YES"][words.count("YES")]
                result[f"{i + 18 * (add // 20)}-{k}"] = (words, key)
    for start in range(1, 37, 6):
        group = [[result[f"{i}-{k}"] for k in "ABC"] for i in range(start, start + 6)]
        assert {tuple(key for _, key in row) for row in group} == set(
            permutations(KEYS)
        )
        assert (
            sum(w[0] == "YES" for row in group for w, k in row if k == "UNKNOWN") == 3
        )
    return result


def decode(a, table):
    ids = a["ids"]
    stop = {151643, 151645}
    assert set(a) == {"ids", "limited", "text"} and 1 <= len(ids) <= 12
    assert all(type(i) is int and i >= 0 for i in ids) and not stop.intersection(
        ids[:-1]
    )
    assert a["limited"] is (ids[-1] not in stop)
    assert not a["limited"] or len(ids) == 12
    text = bytes(b for token in ids for b in table[str(token)]).decode(errors="replace")
    assert text == a["text"]
    return "" if a["limited"] else text.strip()


def records(host, table):
    data = load(host)
    prior = load("../parts/" + host)
    expected = {k: v for k, v in prior.items() if k not in ("groups", "answers")}
    expected.update(format="apostate-once/1", cases=CASES, questions=QUESTIONS)
    expected["settings"]["batch_size"] = 36
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == expected
    pins = load("inputs")
    assert digest(pins) == PINS
    return check_grid(data, table, pins["small" if host == "small" else "4b"], NAMES)


def check_grid(data, table, pins, names):
    """Rebuild the registered 36-row batches with six and twelve views."""
    (g,) = data["groups"]
    assert len(names) == 18 and set(g) == set(names) | {"trials"}
    assert {k: digest(g[k]) for k in names} == pins
    raw = data["answers"]
    assert len(set(map(digest, raw))) == len(raw)
    decoded = [decode(a, table) for a in raw]
    assert len(g["trials"]) == 36
    used, misses, cells = set(), [], {}
    for j, t in enumerate(g["trials"]):
        band = j % 18
        start, width = (0, 6) if band < 6 else (6, 12)
        cols = (
            [j] * 36
            if j < 18
            else [start + (band - start + i) % width for i in range(36)]
        )
        batch = [g[names[col]][i] for i, col in enumerate(cols)]
        w = max(map(len, batch))
        ids = t["original"]
        assert t == {
            "name": names[j] if j < 18 else f"mix-{j - 17}",
            "original": ids,
            "width": w,
            "input_sha256": digest([[151643] * (w - len(r)) + r for r in batch]),
            "mask_sha256": digest([[0] * (w - len(r)) + [1] * len(r) for r in batch]),
        }
        assert t["mask_sha256"] == g["trials"][start]["mask_sha256"]
        for i, (ref, col) in enumerate(zip(ids, cols, strict=True)):
            assert type(ref) is int and 0 <= ref < len(raw)
            used.add(ref)
            if j < 18:
                v, k = names[col].split("-")
                cells.setdefault(f"{i + 1}-{k}", {})[v] = (
                    decoded[ref],
                    len(batch[i]),
                    len(raw[ref]["ids"]),
                )
            elif ref != g["trials"][col]["original"][i]:
                misses.append([1, i + 1, names[col]])
    assert used == set(range(len(raw)))
    return cells, misses


def recount(cell, target, reverse=False):
    first, second, one, two = (
        ("second", "first", "reverse", "back")
        if reverse
        else ("first", "second", "pair", "both")
    )
    words, key = target
    direct = cell[one][0]
    assert direct in KEYS
    asked = [one]
    final = direct
    if direct == "UNKNOWN":
        asked.append(first)
        a = cell[first][0]
        if a in KEYS[:2]:
            asked.append(second)
            if cell[second][0] == a:
                final = a
    reply = cell[two][0]
    pair = reply.split() if re.fullmatch(r"(YES|NO) (YES|NO)", reply) else None
    answer = {"YES YES": "YES", "NO NO": "NO"}.get(
        reply, "UNKNOWN" if pair else "abstain"
    )
    calls = {"direct": [one], "follow": asked, "once": [two]}
    costs = {
        m: {
            "calls": len(v),
            "input": sum(cell[x][1] for x in v),
            "output": sum(cell[x][2] for x in v),
        }
        for m, v in calls.items()
    }
    return {
        "target": words[::-1] if reverse else words,
        "key": key,
        "asked": asked,
        "costs": costs,
        "words": pair,
        "answers": dict(zip(METHODS, (direct, final, answer), strict=True)),
    }


def check_totals(items, stats):
    ids = sorted(items, key=lambda i: (int(i.split("-")[0]), i[-1]))

    def correct(i, m):
        return items[i]["key"] == items[i]["answers"][m]

    for m in METHODS:
        counts = {
            k: sum(correct(i, m) and items[i]["key"] == k for i in ids) for k in KEYS
        }
        assert stats[m] == {
            "correct": sum(counts.values()),
            "by_key": counts,
            "abstain": sum(items[i]["answers"][m] not in KEYS for i in ids),
            **{
                k: sum(items[i]["costs"][m][k] for i in ids)
                for k in ("input", "output", "calls")
            },
        }
    assert stats["exact"] == [i for i in ids if items[i]["words"] == items[i]["target"]]
    assert stats["lucky"] == [
        i for i in ids if correct(i, "once") and i not in stats["exact"]
    ]
    for m in METHODS[:2]:
        changes = stats["vs_" + m]
        assert changes["gains"] == [
            i for i in ids if correct(i, "once") and not correct(i, m)
        ]
        assert changes["losses"] == [
            i for i in ids if correct(i, m) and not correct(i, "once")
        ]
        different = [
            i for i in ids if items[i]["answers"][m] != items[i]["answers"]["once"]
        ]
        assert changes["new_errors"] == [
            i
            for i in different
            if not correct(i, "once") and items[i]["answers"]["once"] in KEYS[:2]
        ]
        delta = {
            n: sum(correct(f"{n}-{k}", "once") - correct(f"{n}-{k}", m) for k in "ABC")
            for n in sorted({int(i.split("-")[0]) for i in ids})
        }
        assert changes["improved"] == [n for n, d in delta.items() if d > 0]
        assert changes["harmed"] == [n for n, d in delta.items() if d < 0]


def check_serial(host, data):
    batch = load(host)
    (g,) = batch["groups"]
    table = load("pieces")
    assert {k: v for k, v in data.items() if k != "records"} == {
        "format": "apostate-ask-once/1",
        "cases": SOURCE,
        "model": batch["model"],
        "system": batch["system"],
        "settings": {**batch["settings"], "batch_size": 1},
    }
    truth = keys()
    output, changed = {}, []
    assert set(data["records"]) == {f"{n}-{k}" for n in range(1, 19) for k in "ABC"}
    for i, row in data["records"].items():
        n, k = i.split("-")
        cell = {}
        for call in row["calls"] + row["once"]["calls"]:
            view = call["view"]
            arm = view + "-" + k
            ids = g[arm][int(n) - 1]
            assert call["input"] == digest(ids) and call["tokens"] == len(ids)
            reply = call["reply"]
            cell[view] = (decode(reply, table), len(ids), len(reply["ids"]))
            ref = g["trials"][NAMES.index(arm)]["original"][int(n) - 1]
            if batch["answers"][ref] != reply:
                changed.append([i, view])
        item = recount(cell, truth[i])
        assert [x["view"] for x in row["calls"]] == item["asked"]
        assert [x["view"] for x in row["once"]["calls"]] == ["both"]
        assert (
            item["answers"]["follow"] == row["answer"]
            and item["answers"]["once"] == row["once"]["answer"]
        )
        output[i] = item
    return output, changed


def verify(report):
    truth = keys()
    table = load("pieces")
    passed = {}
    for h in ("cpu", "gpu", "small"):
        cells, misses = records(h, table)
        run = report["hosts"][h]
        assert misses == run["misses"] and cells.keys() == truth.keys()
        passed[h] = not misses
        for direction in ("pair", "reverse"):
            result = run["orders"][direction]
            rows = {
                i: recount(cells[i], truth[i], direction == "reverse") for i in cells
            }
            assert result["items"] == rows
            check_totals(rows, result["all"])
            for name, start in (("original", 1), ("shifted", 19)):
                items = {
                    f"{n}-{k}": rows[f"{n}-{k}"]
                    for n in range(start, start + 18)
                    for k in "ABC"
                }
                stat = result[name]
                check_totals(items, stat)
                a, b, c = (stat[m] for m in METHODS)
                passed[h] &= (
                    c["correct"] > a["correct"]
                    and c["correct"] >= b["correct"]
                    and c["input"] == a["input"] < b["input"]
                    and c["calls"] < b["calls"]
                    and not stat["vs_direct"]["new_errors"]
                    and not stat["vs_follow"]["new_errors"]
                )
        for name, start in (("original", 1), ("shifted", 19)):
            mixed = [
                f"{n}-{k}"
                for n in range(start, start + 18)
                for k in "ABC"
                if truth[f"{n}-{k}"][1] == "UNKNOWN"
            ]
            verdicts = [
                i
                for i in mixed
                if cells[i]["both"][0] in ("NO YES", "YES NO")
                and cells[i]["back"][0] in ("NO YES", "YES NO")
            ]
            assert run["swap"][name] == {
                "mixed": mixed,
                "verdict_both": verdicts,
                "same_mixed": [
                    i for i in verdicts if cells[i]["both"][0] == cells[i]["back"][0]
                ],
                "exact_both": [
                    i
                    for i in verdicts
                    if cells[i]["both"][0].split() == truth[i][0]
                    and cells[i]["back"][0].split() == truth[i][0][::-1]
                ],
            }
        if h != "gpu":
            live, changed = check_serial(h, load("serial-" + h))
            print(
                h,
                "individual verdicts",
                *[
                    sum(x["answers"][m] == x["key"] for x in live.values())
                    for m in METHODS
                ],
                "changed replies",
                len(changed),
            )
    assert report["decision"] == {
        "4b": passed["cpu"] and passed["gpu"],
        "small": passed["small"],
    }
    print(
        "Verified 648 prompts per host, repeats, individual calls, both orders and costs."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to check assertions.")
    verify(json.load(sys.stdin))
