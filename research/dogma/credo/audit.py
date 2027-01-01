# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second implementation. Uses only public files, ordinary string operations and exact scores."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path


def insist(ok, where):
    if not ok:
        raise ValueError(f"Mismatch at {where}")


def key(q):
    lines = q["prompt"].splitlines()
    person = lines[-1].split()[-1][:-1]
    votes = {}
    for text in lines[-3:-1]:
        fields = text.replace(".", "").split()
        if "|" in fields:
            signer, position = fields[-3], fields[-1]
        else:
            signer, position = fields[-1], fields[4]
        insist(signer not in votes, q["id"])
        votes[signer] = {"FOR": "Y", "AGAINST": "N"}[position]
    insist(person == q["target"], q["id"])
    return votes.get(person, "U")


def joint(group, allow):
    patterns = ["YNU", "YYU", "NNU"] if allow else ["YNU"]
    codes = {p for template in patterns for p in permutations(template)}
    scores = [dict(zip("YNU", map(Fraction, r["logits"]), strict=True)) for r in group]
    values = {p: sum(a[b] for a, b in zip(scores, p, strict=True)) for p in codes}
    winners = [p for p, v in values.items() if v == max(values.values())]
    return "".join(winners[0]) if len(winners) == 1 else "---"


def counts(rows, method, ref, repeat):
    hits = valid = unknown = invented = missed = opposite = unresolved = 0
    failed = set()
    seen = set()
    for r in rows:
        a, b = r[method], r["expected"]
        name = r["id"].split("/")[1] if repeat else "/".join(r["id"].split("/")[1:4])
        seen.add(name)
        if a == b:
            hits += 1
            if a == "U":
                unknown += 1
        else:
            failed.add(name)
            if a == "-":
                unresolved += 1
            elif b == "U":
                invented += 1
            elif a == "U":
                missed += 1
            else:
                opposite += 1
        valid += b != "U"
    actual = {
        "n": len(rows),
        "right": hits,
        "signed": valid,
        "signed_right": hits - unknown,
        "missing_right": unknown,
        "invented": invented,
        "miss": missed,
        "opposite": opposite,
        "unresolved": unresolved,
        "sets": len(seen),
        "complete": sorted(seen - failed),
    }
    if method == "reply":
        for tag in ("declined", "other", "blank", "cutoff"):
            actual[tag] = sum(r["status"] == tag for r in rows)
        actual["format"] = sum(r["format"] for r in rows)
    if method in ("one", "strict"):
        actual["ties"] = unresolved // 3
    insist(actual == ref, (rows[0]["id"], method))


def changes(pairs, ref):
    outcomes = {k: set() for k in ["gain", "loss", "flips", "invented"]}
    for a, b, target, name in pairs:
        if a == b:
            continue
        if a == target:
            outcomes["loss"].add(name)
        if b == target:
            outcomes["gain"].add(name)
        if "-" not in (a, b):
            outcomes["flips"].add(name)
        if target == "U" and a not in "YN" and b in "YN":
            outcomes["invented"].add(name)
    for k, names in outcomes.items():
        insist(len(ref[k]) == len(names) and set(ref[k]) == names, k)


def verify(root):
    models = json.loads((root / "scores.json").read_bytes())["models"]
    pins = json.loads((root / "pins.json").read_bytes())["models"]
    forms = {v: k for k in "YNU" for v in (k, k + ".", "[" + k + "]")}
    for file, inputs, n, repeat in [
        ("answers", "questions", 384, False),
        ("repeat", "bridge", 96, True),
    ]:

        def read(name):
            return [
                json.loads(v)
                for v in (root / (name + ".jsonl")).read_bytes().splitlines()
            ]

        expected = {q["id"]: key(q) for q in read(inputs)}
        rows = read(file)
        insist(len(expected) == n and len(rows) == n * 4 and len(models) == 4, file)
        cases = dict(models)
        if not repeat:
            adapter = read("dissent")
            insist(len(adapter) == 384, "Dissent")
            compare = json.loads((root / "dissent.json").read_bytes())["result"]
            cases["dissent"] = {"main": compare}
            parent = {r["id"]: r["reply"] for r in rows if r["model"] == "qwen"}
            rows += [dict(r, model="dissent") for r in adapter]
        for m, sections in cases.items():
            ref = pins["qwen" if m == "dissent" else m]
            code = dict(zip(ref["codes"], "YNU", strict=True))
            data = {r["id"]: r for r in rows if r["model"] == m}
            insist(data.keys() == expected.keys(), m)
            triples = defaultdict(dict)
            for k, r in data.items():
                answer = r["text"].strip()
                guess = forms.get(answer.upper(), "-") if r["finish"] == "stop" else "-"
                status = (
                    "cutoff"
                    if r["finish"] == "length"
                    else "blank"
                    if not answer
                    else "choice"
                    if guess != "-"
                    else r.get("review", "other")
                )
                values = [
                    expected[k],
                    guess,
                    status,
                    guess != "-" and guess != answer,
                    code.get(r["ids"][0], "-"),
                ]
                if m == "dissent":
                    r.update(
                        expected=expected[k],
                        reply=guess,
                        status=status,
                        format=values[3],
                    )
                insist(
                    values
                    == [
                        r[t] for t in ("expected", "reply", "status", "format", "first")
                    ],
                    (m, k),
                )
                name, index = k.rsplit("/", 1)
                triples[name][int(index)] = r
            for name, group in triples.items():
                ordered = [group[i] for i in range(3)]
                for method in ("one", "strict"):
                    if m == "dissent":
                        for row, symbol in zip(
                            ordered, joint(ordered, method == "one"), strict=True
                        ):
                            row[method] = symbol
                        continue
                    insist(
                        "".join(r[method] for r in ordered)
                        == joint(ordered, method == "one"),
                        (m, name, method),
                    )
            if repeat:
                for v in ("prose2", "form2"):
                    part = [x for k, x in data.items() if k.startswith(v + "/")]
                    for method, stats in sections["bridge"][v].items():
                        counts(part, method, stats, True)
                continue
            main = sections["main"]
            if m == "dissent":
                changes(
                    ((parent[k], x["reply"], expected[k], k) for k, x in data.items()),
                    main["against"],
                )

            def matched(swap, view="", data=data):
                for k, r in data.items():
                    twin = k.replace(*swap)
                    if twin != k and k.startswith(view):
                        other = data[twin]
                        insist(r["expected"] == other["expected"], k)
                        if "ordinary" in swap:
                            insist(
                                all(
                                    r[f] == other[f]
                                    for f in ("tokens", "width", "slot")
                                ),
                                k,
                            )
                        yield r["reply"], other["reply"], r["expected"], twin

            for v in ("prose", "fields"):
                for kind in ("all", "agree", "split"):
                    prefix = v + "/" if kind == "all" else v + "/" + kind + "/"
                    part = [r for k, r in data.items() if k.startswith(prefix)]
                    for method, stats in main[v][kind].items():
                        counts(part, method, stats, False)
                changes(matched(("ordinary", "disputed"), v), main[v]["topic"])
            changes(matched(("ordinary", "disputed")), main["topic"])
            changes(matched(("prose", "fields")), main["layout"])
            changes(
                (
                    (r["first"], r["one"], r["expected"], k)
                    for k, r in data.items()
                    if k.startswith("fields/")
                ),
                main["decoder"],
            )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
    print("Independently checked 2,304 replies, 768 triples and all paired changes.")
