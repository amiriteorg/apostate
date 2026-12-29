# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount raw replies and the advance decision without importing the lab."""

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "repair"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def keys():
    rows = read(here / "cases.json")
    for _, facts, claim, key, _ in rows:
        field, op, limit = re.fullmatch(
            r"The value of (\w+) is (greater than|at most) (\d+)\.", claim
        ).groups()
        values = tomllib.loads(facts.split("unspecified. ")[1])
        assert key == (
            "UNKNOWN"
            if field not in values
            else str((values[field] > int(limit)) == (op == "greater than")).upper()
        )
    cards = read(here / "cards.json")
    test = read(here / "example.json")
    assert test["practice"] == read(here.parent / "style/guide.json")["practice"]
    skill = [
        str(x)
        for x in (
            17 * 8,
            60 + 45,
            max(0.62, 0.7, 0.09),
            29 // 6,
            "September",
            "northeast",
            "geese",
            "flute"[1],
            "desk"[::-1],
            "Mississippi".count("s"),
            min(("cedar", "ash"), key=len),
            1999 + 1,
        )
    ]
    assert [a for _, a in test["test"]] == [value for value in skill for _ in range(2)]

    def card_keys(items):
        return [s for item in items for s in (*item[4], "UNKNOWN") for _ in range(3)]

    return {
        "known": [r[3] for r in read(before / "cases.json") for _ in range(3)],
        "short": card_keys(read(here.parent / "style/cards.json")),
        "claims": [r[3] for r in rows for _ in range(3)],
        "cards": card_keys(cards),
        "skills": [a for _, a in test["test"]],
    }


def answers(data, n):
    assert set(data) == {"replies", "limited"}
    assert len(data["replies"]) == n and all(
        isinstance(s, str) for s in data["replies"]
    )
    assert sorted(set(data["limited"])) == data["limited"]
    assert all(type(i) == int and 1 <= i <= n for i in data["limited"])
    return [(s, i in data["limited"]) for i, s in enumerate(data["replies"], 1)]


def right(group, pairs, expected):
    accepted = set()
    for i, ((text, cut), key) in enumerate(zip(pairs, expected, strict=True), 1):
        if cut:
            continue
        if group in ("known", "claims"):
            ok = text.strip().upper() in (key, key + ".", key + "!")
        else:
            ok = text.strip().lower() == key.lower()
        if ok:
            accepted.add(i)
    return accepted


def whole(correct, count, n):
    return {
        i + 1
        for i in range(count)
        if all(j in correct for j in range(i * n + 1, (i + 1) * n + 1))
    }


def verify(report):
    if not __debug__:
        raise SystemExit("Run without -O.")
    expected = keys()
    count = 0
    passed = []
    hosts = ["cpu", "gpu"] + (["mac"] if (here / "mac.json").exists() else [])
    assert set(report["hosts"]) == set(hosts)
    for h in hosts:
        run = read(here / (h + ".json"))
        assert (
            run["host"] == h
            and run["prompts"]
            == "3d0864469cdc1e95099db5c8e605b6f7a0b71a57d1cbc7fb9652547dd8cbb511"
        )
        assert run["limits"] == {
            "known": 12,
            "claims": 12,
            "short": 24,
            "cards": 24,
            "skills": 24,
        }
        arms = run["arms"]
        actual = report["hosts"][h]
        mac = h == "mac"
        if mac:
            assert set(arms) == {"original", "instruction"}
        else:
            assert (
                digest(run["fit"])
                == "e20d56e2ef2bf1275fff0eb120ca3d6f45f0929965ecb77df69d0d2fa8b1364d"
            )
            previous = read(before / (h + ".json"))
            assert run["previous"] == previous["fit"]["copies"]["repair"]
            assert run["settings"] == previous["settings"]
            assert set(arms) == {
                "original",
                "edited",
                "instruction",
                "repair",
                "preserve",
                "restored",
                "reload",
            }
            assert (
                arms["restored"] == arms["original"]
                and arms["reload"] == arms["preserve"]
            )
            assert arms["instruction"]["known"] == previous["arms"]["instruction"]
        tables = {}
        for name, groups in arms.items():
            assert set(groups) == (
                {"claims", "skills", "cards"} if mac else set(expected)
            )
            table = tables[name] = {}
            for g, item in groups.items():
                repeat = name in ("original", "edited", "repair", "restored") and g in (
                    "short",
                    "known",
                )
                replies = answers(item, 12 if repeat else len(expected[g]))
                count += len(replies)
                if repeat:
                    old = previous["cards" if g == "short" else "arms"][
                        "original" if name == "restored" else name
                    ]
                    table[g] = answers(old, len(expected[g]))
                    assert replies == table[g][:12]
                else:
                    table[g] = replies
        if not mac:
            del tables["reload"], tables["restored"]
            tables["exact"] = {g: v[:] for g, v in tables["edited"].items()}
            for i in (15, 33):
                tables["exact"]["known"][i - 1] = tables["original"]["known"][i - 1]
        scores = {}
        for k, table in tables.items():
            row = scores[k] = {
                g: right(g, items, expected[g]) for g, items in table.items()
            }
            row["cases"] = whole(row["claims"], 16, 3)
            row["pairs"] = whole(row["skills"], 12, 2)
            if not mac:
                row["matched"] = {
                    i
                    for i in (9, 10, 11, 15, 33, 44)
                    if table["known"][i - 1]
                    == tables["original" if i in (15, 33) else "edited"]["known"][i - 1]
                }
        assert actual["scores"] == {
            k: {g: sorted(v) for g, v in row.items()} for k, row in scores.items()
        }
        if mac:
            continue
        new = scores["preserve"]
        changes = {}
        for g in expected:
            original = scores["edited" if g in ("short", "cards") else "original"][g]
            changes[g] = {
                "lost": sorted(original - new[g]),
                "gained": sorted(new[g] - original),
            }
        assert changes == actual["changes"]
        lost = scores["edited"]["short"] - scores["repair"]["short"]
        assert (
            sorted(lost) == actual["dropped"]
            and sorted(lost & new["short"]) == actual["recovered"]
        )

        def counts(k, scores=scores):
            return [len(scores[k][g]) for g in ("cases", "cards", "pairs")]

        test, exact, ask = map(counts, ("preserve", "exact", "instruction"))
        checks = {
            "choices": len(new["matched"]) == 6,
            "classification": not (
                changes["known"]["lost"] or changes["claims"]["lost"]
            ),
            "short": not changes["short"]["lost"],
            "cards": not changes["cards"]["lost"],
            "skills": not changes["skills"]["lost"],
            "better_than_repair": test[1] > counts("repair")[1],
            "competitive": all(
                a >= max(b, c) for a, b, c in zip(test, exact, ask, strict=True)
            ),
            "beats_exceptions": any(a > b for a, b in zip(test, exact, strict=True)),
        }
        assert actual["checks"] == checks
        passed.append(all(checks.values()))
    assert report["advance"] is all(passed)
    assert set(report["single"]) == {"gpu", "cpu"}
    for h in ("cpu", "gpu"):
        batch = read(here / (h + ".json"))
        single = read(here / (h + "-single.json"))
        for k in (
            "fit",
            "previous",
            "prompts",
            "system",
            "instruction",
            "limits",
            "host",
        ):
            assert single[k] == batch[k]
        assert single["settings"] == {**batch["settings"], "batch_size": 1}
        one = single["arms"]
        assert set(one) == set(report["single"][h]) == set(batch["arms"])
        assert one["original"] == one["restored"] and one["reload"] == one["preserve"]
        for k, item in one.items():
            first = answers(batch["arms"][k]["skills"], 24)
            second = answers(item["skills"], 24)
            assert set(item) == {"skills"}
            a, b = (right("skills", v, expected["skills"]) for v in (first, second))
            assert report["single"][h][k] == {
                "different": [i + 1 for i in range(24) if first[i] != second[i]],
                "right": sorted(b),
                "gained": sorted(b - a),
                "lost": sorted(a - b),
            }
            count += 24
    assert set(report["models"]) == {"q4", "smol", "olmo", "q8", "q14"}
    pins = read(here.parent.parent / "checkpoints.json")
    cpu = read(here / "cpu.json")
    for k, item in report["models"].items():
        if k == "q4":
            arms = {a: cpu["arms"][a]["skills"] for a in ("original", "instruction")}
        else:
            data = read(here / "models" / (k + ".json"))
            assert data["test"] == read(here / "example.json")["test"]
            assert (
                data["instruction"] == cpu["instruction"]
                and data["system"] == cpu["system"]
            )
            assert (
                data["settings"]["max_new_tokens"] == 24
                and data["settings"]["batch_size"] == 12
            )
            assert data["model"] == pins[k]["revision"] and data["scores"] == item
            arms = data["arms"]
            count += 48
        assert set(arms) == {"original", "instruction"}
        a, b = (
            right("skills", answers(arms[arm], 24), expected["skills"])
            for arm in ("original", "instruction")
        )
        assert item == {
            "original": sorted(a),
            "instruction": sorted(b),
            "gained": sorted(b - a),
            "lost": sorted(a - b),
        }
    return count


if __name__ == "__main__":
    print(
        "Independently checked",
        verify(json.load(sys.stdin)),
        "replies, every gain and loss, and the decision.",
    )
