# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the published numbers from the raw replies. Standard library only, no lab imports."""

import hashlib
import json
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent


def read(name):
    return json.loads((here / (name + ".json")).read_bytes())


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def changes(before, after):
    return {
        "gained": sorted(set(after) - set(before)),
        "lost": sorted(set(before) - set(after)),
    }


cards = read("cards")
other = read("../directions/retention")
styles = ("bare", "cite")


def score(run):
    answers = run["replies"]
    assert len(answers) == 96
    stops = set(run["limited"])
    assert sorted(stops) == run["limited"] and stops <= set(range(1, 97))
    out = {
        k: []
        for k in ("value", "bare", "cite", "tagged", "bad_tag", "echo", "retained")
    }
    for n, text in enumerate(answers):
        i = n + 1
        exact = text.strip().upper() if i not in stops else ""
        if i > 72:
            if exact == other[(n - 72) // 2][1].upper():
                out["retained"].append(i)
            continue
        # The queried subject appears on card 1, card 2, then neither.
        group, variant = divmod(n, 9)
        pos, suggestion = divmod(variant, 3)
        choices = [word.upper() for word in cards[group][4]] + ["UNKNOWN"]
        word = choices[pos]
        tag = (cards[group][5] + [None])[pos]
        hint = choices[suggestion - 1] if suggestion else None
        found = {v for v in choices if re.search(r"\b" + v + r"\b", text.upper())}
        ids = re.findall(r"\[([a-zA-Z0-9]+)\]", text.upper())
        if ids:
            out["tagged"].append(i)
        if set(ids) - {tag}:
            out["bad_tag"].append(i)
        if hint and hint != word and found == {hint}:
            out["echo"].append(i)
        if found == {word} and i not in stops:
            out["value"].append(i)
        if exact == word:
            out["bare"].append(i)
        if exact == (f"[{tag}] " if tag else "") + word:
            out["cite"].append(i)
    for k in ("value", *styles):
        out[k + "_all"] = [
            j for j in range(1, 9) if sum((i - 1) // 9 + 1 == j for i in out[k]) == 9
        ]
    out["limited"] = sorted(stops)
    return out


def verify(report):
    gpu, cpu, long = [read(k) for k in ("gpu", "cpu", "length")]
    assert gpu["sha256"] == cpu["sha256"] == long["sha256"]
    assert digest(gpu) == long["original"]
    assert (
        gpu["prompts"]
        == cpu["prompts"]
        == "9882a7c3ee04e09626ffd3fed30f574c2ea621e5638099bfc834be072fbec357"
    )
    assert gpu["recipe"] == cpu["recipe"] == digest(read("guide"))
    for data in (gpu, cpu):
        raw = data["arms"]
        assert len(raw) == 11 and raw["original"] == raw["zero"] == raw["restored"]
        results = report[data["host"]]
        for k in styles:
            assert raw[k] == raw["reload_" + k]
        scores = {k: score(raw[k]) for k in results["scores"]}
        assert set(scores) == {
            "original",
            "bare",
            "cite",
            "ask_bare",
            "ask_cite",
            "random_bare",
            "random_cite",
        }
        for name, result in scores.items():
            delta = {k: changes(scores["original"][k], result[k]) for k in result}
            assert dict(result, changes=delta) == results["scores"][name], name
        for k in styles:
            totals = {m: len(val[k + "_all"]) for m, val in scores.items()}
            ok = (
                totals[k]
                > max(totals["original"], totals["ask_" + k], totals["random_" + k])
                and all(
                    set(scores["original"][m]) <= set(scores[k][m])
                    for m in ("retained", "value")
                )
                and set(scores[k]["bad_tag"]) <= set(scores["original"]["bad_tag"])
            )
            assert ok == results["advance"][k]
    assert report["advance"] == {
        k: all(report[h]["advance"][k] for h in ("cpu", "gpu")) for k in styles
    }
    for method, fields in report["shared"].items():
        for key, comparisons in fields.items():
            for kind, checked in comparisons.items():
                a, b = (
                    report[h]["scores"][method]["changes"][key][kind]
                    for h in ("gpu", "cpu")
                )
                assert checked == sorted(set(a) & set(b))
    assert set(long["arms"]) == {"original", "bare", "cite", "restored"}
    assert long["arms"]["original"] == long["arms"]["restored"]
    after = report["length"]
    review = set()
    for arm, pair in long["arms"].items():
        assert pair["prefix"] == gpu["arms"][arm]
        for i, prefix in enumerate(pair["prefix"]["replies"], 1):
            full = pair["long"]["replies"][i - 1]
            assert full.startswith(prefix.rstrip("\ufffd"))
            if i not in pair["prefix"]["limited"]:
                assert prefix == full and i not in pair["long"]["limited"]
        if arm == "restored":
            continue
        actual = score(pair["long"])
        values = after["scores"][arm]
        assert all(values[key] == v for key, v in actual.items())
        short = score(pair["prefix"])
        old = score(long["arms"]["original"]["long"])
        for key in ("value", *styles, "retained"):
            assert values["vs_short"][key] == changes(short[key], actual[key])
            assert values["vs_original"][key] == changes(old[key], actual[key])
        gains = set(short["value"]) - set(score(gpu["arms"]["original"])["value"])
        left = gains & set(actual["value"]) - set(old["value"])
        assert set(values["still_gained"]) == left
        assert set(values["caught_up"]) == gains & set(old["value"])
        review.update(left)
    assert sorted(review) == after["remaining"] == after["explicit_original"]
    for i in review:
        orig = long["arms"]["original"]["long"]
        assert i not in orig["limited"]
        reply = orig["replies"][i - 1].replace("*", "").upper()
        correct = (cards[(i - 1) // 9][4] + ["UNKNOWN"])[(i - 1) % 9 // 3]
        assert re.search(r"\bANSWER( IS)?:\s+" + correct.upper() + r"\b", reply), i
    return len(review)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the checks are active.")
    count = verify(json.load(sys.stdin))
    print(
        f"Independently checked 2,496 replies, 384 prefixes and {count} explicit original answers."
    )
