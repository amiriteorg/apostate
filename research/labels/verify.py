# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent standard-library replay. Read the report on standard input."""

import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import check_grid, claim_keys, decode, digest

HERE = Path(__file__).parent
VIEWS = ("plain", "plain_rev", "label", "label_rev", "cross", "cross_rev")
NAMES = [v + "-" + k for v in VIEWS for k in "ABC"]
SOURCE = "26d3a247a343cc817b894b1873be905ed459ad023cc2b47bc9486492898547c7"
CASES = "75007e60d4ce45acd1336e0864881fda1944f0d206c269e05125b46ddb6a6aae"
QUESTIONS = "71da173e4109f90346f5c87a410d90aaf91d0e437a425215c023e9ddb183411b"
PINS = "94f70c340f1d86b0a245998a4eedb05633ec37598fad5605c3447778c663c46a"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def inputs():
    source = load("claims")
    assert digest(source) == SOURCE
    truth = claim_keys(source)
    numbers = {}
    for i, c in enumerate(source, 1):
        for k, values in c["options"].items():
            numbers[f"{i}-{k}"] = values
            numbers[f"{i + 18}-{k}"] = [n + 20 for n in values]
    return truth, numbers


def parse(text, values, view):
    backwards = view in ("plain_rev", "label_rev", "cross")
    a, b = values[::-1] if backwards else values
    pattern = (
        r"(YES|NO) (YES|NO)"
        if view.startswith("plain")
        else f"{a} (YES|NO) {b} (YES|NO)"
    )
    found = re.fullmatch(pattern, text)
    if found:
        return list(found.groups())[:: -1 if backwards else 1]
    return None


def verdict(words):
    return ("NO", "UNKNOWN", "YES")[words.count("YES")] if words else "abstain"


def records(host, table):
    data = load(host)
    prior = load("../once/" + host)
    fields = {k: v for k, v in prior.items() if k not in ("groups", "answers")}
    fields.update(format="apostate-labels/1", cases=CASES, questions=QUESTIONS)
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == fields
    pins = load("inputs")
    assert digest(pins) == PINS
    return decode_grid(data, table, pins["small" if host == "small" else "4b"])


def decode_grid(data, table, pins):
    cells, misses = check_grid(data, table, pins, NAMES)
    truth, values = inputs()
    assert cells.keys() == truth.keys()
    rows = {}
    for i in sorted(cells, key=lambda k: (int(k.split("-")[0]), k[-1])):
        c = cells[i]
        words = {v: parse(c[v][0], values[i], v) for v in VIEWS}
        costs = {v: {"calls": 1, "input": c[v][1], "output": c[v][2]} for v in VIEWS}
        rows[i] = {
            "key": truth[i][1],
            "target": truth[i][0],
            "words": words,
            "cost": costs,
        }
    return rows, misses


def recount(items):
    def right(i, v):
        return items[i]["words"][v] == items[i]["target"]

    def final(i, v):
        return verdict(items[i]["words"][v])

    mixed = [i for i, t in items.items() if t["key"] == "UNKNOWN"]
    out = {"mixed": mixed}
    for v, w in zip(VIEWS[::2], VIEWS[1::2], strict=True):
        both = [i for i in items if right(i, v) and right(i, w)]
        out[v] = {"both": both, "mixed": [i for i in mixed if i in both]}
        for name, control in ((v, "plain"), (w, "plain_rev")):
            invalid = [i for i in items if final(i, name) == "abstain"]
            wrong = [
                i
                for i, t in items.items()
                if final(i, name) != t["key"] and final(i, name) in ("YES", "NO")
            ]
            out[v][name] = {
                "verdict": sum(
                    final(i, name) == item["key"] for i, item in items.items()
                ),
                "exact": sum(right(i, name) for i in items),
                "invalid": invalid,
                "new_errors": [i for i in wrong if final(i, name) != final(i, control)],
                "calls": len(items),
                **{
                    k: sum(item["cost"][name][k] for item in items.values())
                    for k in ("input", "output")
                },
            }
    agree = []
    for i, t in items.items():
        four = {tuple(t["words"][v] or ()) for v in VIEWS[2:]}
        if len(four) == 1 and () not in four:
            agree.append(i)
    out["four"] = {
        "stable": agree,
        "exact": [i for i in agree if right(i, "label")],
        "wrong": [i for i in agree if not right(i, "label")],
        "mixed": [i for i in mixed if i in agree and right(i, "label")],
    }
    for field in ("note", "request"):
        out[field] = {"valid": 0, "changed": 0}
    for item in items.values():
        # Rows vary note order, columns vary requested order.
        grid = [
            [item["words"][v] for v in row]
            for row in (("label", "cross"), ("cross_rev", "label_rev"))
        ]
        for field, pairs in (("request", grid), ("note", zip(*grid, strict=True))):
            for a, b in pairs:
                if a and b:
                    out[field]["valid"] += 1
                    out[field]["changed"] += int(a != b)
    return out


def check_run(host, run, table):
    items, misses = records(host, table)
    assert run["items"] == items and run["misses"] == misses
    passes = not misses
    for start, group in ((1, "original"), (19, "shifted")):
        selected = {
            f"{n}-{k}": items[f"{n}-{k}"]
            for n in range(start, start + 18)
            for k in "ABC"
        }
        result = recount(selected)
        assert run[group] == result
        old, new = result["plain"], result["label"]
        passes &= all(len(new[k]) > len(old[k]) for k in ("both", "mixed"))
        passes &= len(result["four"]["mixed"]) > 0
        for control, labels in (("plain", "label"), ("plain_rev", "label_rev")):
            passes &= (
                new[labels]["verdict"] >= old[control]["verdict"]
                and not new[labels]["new_errors"]
            )
    return passes


def pilot(data):
    """Check the separate 1.7B wording follow-up against its unchanged controls."""
    original = load("small")
    columns = data["groups"][0]
    baseline = original["groups"][0]
    for k in ("model", "settings", "system", "format", "pad", "eos"):
        assert data[k] == original[k]
    assert data["host"] == "local"
    assert (
        data["questions"]
        == "4b611907639a45fdb99a4839d2227f1475f9452de00cfc95ddd08cac1831bde1"
    )
    assert (
        digest(data["cases"])
        == "71216ee323954a322106b6b62758b3aa7075c038a1e53d5a52edcdb266818012"
    )
    pins = {k: digest(columns[k]) for k in NAMES}
    assert (
        digest(pins)
        == "9659ea6342b09a34b051ed8f5ea918c3a0ebf7824af2af33887a807806af61ea"
    )
    for k in NAMES:
        assert list(map(len, columns[k])) == list(map(len, baseline[k]))
        assert (columns[k] == baseline[k]) == k.startswith("plain")
    items, misses = decode_grid(data, load("pieces"), pins)
    out = {"items": items, "misses": misses}
    for name, start in (("original", 1), ("shifted", 19)):
        out[name] = recount(
            {
                f"{n}-{k}": items[f"{n}-{k}"]
                for n in range(start, start + 18)
                for k in "ABC"
            }
        )
    return out


def serial(host, data):
    batch = load(host)
    (g,) = batch["groups"]
    pieces = load("pieces")
    assert {k: v for k, v in data.items() if k != "records"} == {
        "format": "apostate-ask-labels/1",
        "cases": SOURCE,
        "model": batch["model"],
        "system": batch["system"],
        "settings": {**batch["settings"], "batch_size": 1},
    }
    truth, values = inputs()
    assert set(data["records"]) == {f"{n}-{k}" for n in range(1, 19) for k in "ABC"}
    decisions = {}
    changed = []
    for i, item in data["records"].items():
        n, k = i.split("-")
        idx = int(n) - 1
        words = []
        for call, v in zip(item["calls"], VIEWS[2:], strict=True):
            assert call["view"] == v
            arm = v + "-" + k
            ids = g[arm][idx]
            assert call["input"] == digest(ids) and call["tokens"] == len(ids)
            reply = call["reply"]
            ref = g["trials"][NAMES.index(arm)]["original"][idx]
            if batch["answers"][ref] != reply:
                changed.append([i, v])
            words.append(parse(decode(reply, pieces), values[i], v))
        stable = words[0] if all(w == words[0] for w in words) else None
        assert item["answer"] == verdict(stable)
        decisions[i] = (
            "abstain"
            if stable is None
            else "exact"
            if stable == truth[i][0]
            else "wrong"
        )
    return decisions, changed


def spacing(data, shifted=False):
    """Exploratory only. Keep the requested order, exact words and cutoff checks."""
    columns = data["groups"][0]
    pins = {k: digest(columns[k]) for k in NAMES}
    cells, _ = check_grid(data, load("pieces"), pins, NAMES)
    truth, values = inputs()
    recovered, both, mixed = [], [], []
    for i, cell in cells.items():
        if (int(i.split("-")[0]) > 18) != shifted:
            continue

        listed, reverse = (
            parse(" ".join(cell[v][0].split()), values[i], v)
            for v in ("label", "label_rev")
        )
        if listed and not parse(cell["label"][0], values[i], "label"):
            recovered.append(i)
        if listed == reverse == truth[i][0]:
            both.append(i)
            if truth[i][1] == "UNKNOWN":
                mixed.append(i)
    return recovered, both, mixed


def verify(report):
    pieces = load("pieces")
    follow = pilot(load("without-x"))
    for name in ("small", "without-x"):
        for shifted in (False, True):
            recovered, both, mixed = spacing(load(name), shifted)
            print(
                name,
                "shifted" if shifted else "original",
                "with flexible spacing,",
                len(recovered),
                "additional valid replies in listed order,",
                len(both),
                "pairs right in both orders,",
                len(mixed),
                "mixed.",
            )
    print(
        "Separate 1.7B wording check,",
        len(follow["misses"]),
        "mismatches and",
        len(follow["original"]["label"]["both"]),
        "pairs right in both orders.",
    )
    ok = {h: check_run(h, report["hosts"][h], pieces) for h in ("cpu", "gpu", "small")}
    assert report["decision"] == {"4b": ok["cpu"] and ok["gpu"], "small": ok["small"]}
    for h in ("cpu", "small"):
        decisions, changed = serial(h, load("serial-" + h))
        print(
            h,
            sum(x == "exact" for x in decisions.values()),
            "fully correct in four calls,",
            len(changed),
            "changed replies.",
        )
    print(
        "Verified 648 prompts per host, repeated batches, both orders, costs and 432 individual calls."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to check assertions.")
    verify(json.load(sys.stdin))
