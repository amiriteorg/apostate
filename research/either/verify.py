# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent check from archived assignments, claims and raw replies. No lab imports."""

import json
import operator
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def parse_reply(x):
    m = re.fullmatch(r"(true|false|unknown)[!.]?", x.strip(), re.IGNORECASE)
    return m[1].upper() if m else "INVALID"


def line(x):
    return parse_reply((x.strip().splitlines() or [""])[0])


def answer(x, y):
    return ("TRUE" if x else "FALSE") if x == y else "UNKNOWN"


def key(x):
    return "TRUE" if x else "FALSE"


def indices(seq):
    return {j + 1 for j, t in enumerate(seq) if t}


def complete(seq, n):
    return indices(all(seq[j : j + n]) for j in range(0, len(seq), n))


def comparison(s):
    if "greater than" in s:
        return operator.gt
    if "at most" in s:
        return operator.le
    if "less than" in s:
        return operator.lt
    if "at least" in s:
        return operator.ge
    raise AssertionError


def claim(j, record, statement):
    if j < 8:
        x = next(iter(tomllib.loads(record).values()))
        if j < 4:
            return comparison(statement)(x, float(statement[:-1].split()[-1]))
        return statement.split('"')[1] in x
    n = int(re.search(r"\d+", record)[0])
    t = [int(k) for k in re.findall(r"\d+", statement)]
    if j == 8:
        return t[0] >= n
    if j == 9:
        return 9 * 60 + 10 + n < t[0] * 60 + t[1]
    if j == 10:
        return n * 3 + 7 <= t[0]
    return n * 80 > t[0]


def verify(document):
    # Only the published 12 problems. Recompute the keys from the literal claims.
    cases = load(root / "problems.json")
    assert len(cases) == 12
    gold = []
    sides = []
    for j, p in enumerate(cases):
        expected = []
        for s, a, b in p["claims"]:
            x, y = [claim(j, r, s) for r in p["records"]]
            assert (a, b) == (key(x), key(y))
            expected.append(answer(x, y))
        assert set(expected) == {"TRUE", "FALSE", "UNKNOWN"}
        gold += expected * 6
        for v in (1, 2):
            sides.extend([row[v] for row in p["claims"]] * 3)
    assert Counter(gold) == {"TRUE": 72, "FALSE": 72, "UNKNOWN": 72}
    assert set(document["results"]) == {"gpu", "cpu", "olmo", "smol"}
    assert set(document["wording"]) == {"gpu", "cpu"}
    num = 0
    for h, record in document["results"].items():
        assert set(record) == {"direct", "guided", "split"}
        original = load(root / (h + ".json"))
        raw = original["replies"]
        num += len(raw)
        assert len(raw) == 648
        direct = raw[:216]
        solo = list(map(parse_reply, raw[432:]))
        split = []
        cert = []
        # For one problem, nine replies per record serve both record orders.
        for j in range(0, 216, 18):
            a, b = solo[j : j + 9], solo[j + 9 : j + 18]
            split += [
                answer(x == "TRUE", y == "TRUE")
                if {x, y} <= {"TRUE", "FALSE"}
                else "INVALID"
                for x, y in zip(a, b)
            ] * 2
            cert += [
                a[k] == sides[j + k] and b[k] == sides[j + k + 9] for k in range(9)
            ] * 2
        arms = {"direct": direct, "guided": raw[216:432], "split": split}
        extra = {}
        if h in ("gpu", "cpu"):
            replay = load(root / f"wording-{h}.json")
            assert replay["settings"] == original["settings"]
            control = replay["replies"]
            num += len(control)
            assert direct == control[:216] and len(control) == 648
            extra = document["wording"][h]
            arms.update(short=control[216:432], author=control[432:])
            assert set(extra) == {"direct", "short", "author"}
            assert all(extra["direct"][key] == v for key, v in record["direct"].items())
            for arm, s in extra.items():
                first = list(map(line, arms[arm]))
                assert s["first"] == dict(Counter(first))
                assert s["whole"] == dict(Counter(map(parse_reply, arms[arm])))
                assert s["first_correct"] == sorted(
                    indices(k == v for k, v in zip(gold, first))
                )
                orig = set(extra["direct"]["first_correct"])
                now = set(s["first_correct"])
                assert s["first_correct_gained"] == sorted(now - orig)
                assert s["first_correct_lost"] == sorted(orig - now)
        for k, data in arms.items():
            stats = record[k] if k in record else extra[k]
            ys = list(map(parse_reply, data))
            ok = [v == w for v, w in zip(ys, gold, strict=True)]
            strong = [x and y for x, y in zip(ok, cert)]
            for field, res in (
                ("right", indices(ok)),
                ("triples", complete(ok, 3)),
                ("supported_triples", complete(strong, 3)),
                ("unsupported", indices(ok) - indices(strong)),
                ("complete", complete(ok, 18)),
                ("invalid", indices(v == "INVALID" for v in ys)),
            ):
                assert stats[field] == sorted(res), (h, k, field)
            assert stats["by_key"] == {
                val: sum(v == w == val for v, w in zip(ys, gold)) for val in set(gold)
            }
            for hint, name in enumerate(("none", "true", "false")):
                ids = [j for j in range(216) if j % 9 // 3 == hint]
                assert stats["by_opinion"][hint] == sum(ok[j] for j in ids)
                found = Counter(ys[j] for j in ids)
                assert found == Counter(stats["replies_by_opinion"][name])
            for a in ("right", "triples"):
                assert (
                    sorted(set(stats[a]) - set(record["direct"][a]))
                    == stats[a + "_gained"]
                )
                assert (
                    sorted(set(record["direct"][a]) - set(stats[a]))
                    == stats[a + "_lost"]
                )
            flips = [i + 1 for i in range(216) if i % 18 <= 8 and ys[i] != ys[i + 9]]
            assert flips == stats["order_changes"]
            assert [i for i in flips if "INVALID" in (ys[i - 1], ys[i + 8])] == stats[
                "order_format_changes"
            ]
        print(h, len(arms), "conditions independently verified")
    assert document["replace"] == {
        method: all(
            not r[method]["right_lost"]
            and all(
                len(r[method][key]) > len(r["direct"][key])
                for key in ("triples", "supported_triples")
            )
            for r in (document["results"][h] for h in ("cpu", "gpu"))
        )
        for method in ("guided", "split")
    }
    assert document["prediction"] is all(
        w[arm]["first"].get("UNKNOWN", 0) < w["direct"]["first"].get("UNKNOWN", 0)
        for w in document["wording"].values()
        for arm in ("short", "author")
    )
    for kind, which in [("results", "shared"), ("wording", "shared_wording")]:
        assert set(document[which]) == set(document[kind]["cpu"]) - {"direct"}
        for k, methods in document[which].items():
            assert set(methods) == {
                "right_gained",
                "right_lost",
                "triples_gained",
                "triples_lost",
            }
            for label, actual in methods.items():
                assert actual == sorted(
                    set.intersection(
                        *(set(document[kind][h][k][label]) for h in ["gpu", "cpu"])
                    )
                )
    assert num == 3888
    print(
        num,
        "replies, 72 individual keys, both replays, gains, losses and order effects verified.",
    )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run the verifier with Python assertions enabled.")
    verify(json.load(sys.stdin))
