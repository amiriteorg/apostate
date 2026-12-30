# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild keys from listed facts and recount the published tokens with the standard library."""

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import decode, digest
from research.split.verify import grid

HERE = Path(__file__).parent
CASES = "702cbc304ed38d23cadd324efd62c41e0f2a4f9b53a9d7aeedf5340ba56cf1e9"
QUESTIONS = "fdb009d285fd3989b45cc2796f56dff70c29bae735b79a513cc46bbee855fcd5"
PINS = "e232a53870b89f1d8718f2f2ae207594d413097c026eb343d3ffd21e7bc5f57e"
BRIEF_QUESTIONS = "b76a7cb78fa0900b0c29aa1aba891cb9499f2846de68c856492e525769e79b16"
BRIEF_PINS = "ecf356dafa63776ed918560c7fefa8382ba1333f9fe669b442a29782a00db903"
SAMPLE = "1c72ba79bd05425c35a8973cfb911af7c93157b74aadac8397c02d89eb5e8958"
PLAIN = "9b6afeeb5e2d130eb10c1678e68e1ae76bb9832b5d4856faf5c8bc9a36c20e51"
SIDES = ("left", "right")
METHODS = ("direct", "separate", "roster")
COLUMNS = [f"{v}-{j}" for v in ("direct", *SIDES) for j in range(1, 9)]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def decision(pair):
    if None in pair:
        return None
    if tuple(pair) == ("NO", "NO"):
        return "NO"
    return "YES" if "YES" in pair else "UNKNOWN"


def single(text):
    return text if text in ("YES", "NO", "UNKNOWN") else None


def records():
    scenes = load("scenes")
    assert len(scenes) == 24 and digest(scenes) == CASES
    rows = []
    for i, c in enumerate(scenes):
        first, second, other = c["names"]
        a, b, d, e = c["facts"]
        tests = []
        for j in range(8):
            k = j ^ c["mask"]
            named = not k % 2
            left = c["target"] == "left"
            first_matches, second_matches = (
                (bool(k & 2), bool(k & 4)) if left else (bool(k & 4), bool(k & 2))
            )
            entries = [
                [first if named or not left else other, a if first_matches else b],
                [second if named or left else other, d if second_matches else e],
            ]
            if c["first"] == "right":
                entries.reverse()
            row = {
                "rule": c["rule"],
                "entries": entries,
                "left": [first, a],
                "right": [second, d],
            }
            listed = dict(entries)
            pair = tuple(
                "UNKNOWN" if n not in listed else "YES" if listed[n] == x else "NO"
                for n, x in (row["left"], row["right"])
            )
            plain = {
                "record": " ".join([c["rule"]] + [" ".join(item) for item in entries]),
                "left": first + " " + a,
                "right": second + " " + d,
            }
            tests.append((row, plain, pair, k))
        assert (
            sorted(decision(t[2]) for t in tests)
            == ["NO", "UNKNOWN", "UNKNOWN"] + ["YES"] * 5
        )
        rows.append(tests)
    assert all(
        sorted(group[j][3] for group in rows) == sorted(list(range(8)) * 3)
        for j in range(8)
    )
    return rows


def recount(host, data, *, brief=False):
    prefix = "brief/" if brief else ""
    fields = load("../everyday/" + host)
    del fields["answers"], fields["groups"]
    fields.update(
        format="apostate-roster-brief/1" if brief else "apostate-roster/1",
        cases=CASES,
        questions=BRIEF_QUESTIONS if brief else QUESTIONS,
    )
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == fields
    pins = load(prefix + "inputs")
    assert digest(pins) == (BRIEF_PINS if brief else PINS)
    labels, misses = grid(host, data, pins, load(prefix + "pieces"), COLUMNS, (8, 8, 8))
    g = data["groups"][0]
    assert all(len(t["original"]) == 24 for t in g["trials"])
    for start in range(0, 24, 8):
        for j in range(8):
            for bit in (1, 2, 4):
                for a, b in zip(
                    g[COLUMNS[start + j]], g[COLUMNS[start + (j ^ bit)]], strict=True
                ):
                    assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
    out = {"misses": misses, "costs": {}, "changes": {}}
    rows = records()
    for method in METHODS:
        counts = {
            k: []
            for k in (
                "correct",
                "invalid",
                "missed",
                "wrong",
                "unsupported",
                "settled",
                "withdraw_no",
                "withdraw_yes",
                "stable",
                "complete",
                "distractor",
            )
        }
        if method != "direct":
            counts.update(pair=[], masked=[], absent_correct=[])
        cost = {"calls": 0, "input": 0, "output": 0}
        for i, group in enumerate(rows):
            right = []
            answers = {}
            for j, (_, _, pair, code) in enumerate(group):
                name = f"{i + 1}-{j + 1}"
                expected = decision(pair)
                predicted = []
                for pos in [0] if method == "direct" else [1, 2]:
                    if method == "roster" and pair[pos - 1] == "UNKNOWN":
                        predicted.append("UNKNOWN")
                        continue
                    idx = 8 * pos + j
                    ref = g["trials"][idx]["original"][i]
                    cost["calls"] += 1
                    cost["input"] += len(g[COLUMNS[idx]][i])
                    cost["output"] += len(data["answers"][ref]["ids"])
                    predicted.append(single(labels[ref]))
                got = predicted[0] if method == "direct" else decision(predicted)
                answers[code] = (j + 1, got)
                if got == expected:
                    key = "correct"
                    right.append(code)
                    if "UNKNOWN" in pair and got == "YES":
                        counts["settled"].append(name)
                elif got is None:
                    key = "invalid"
                elif got == "UNKNOWN":
                    key = "missed"
                elif expected == "UNKNOWN":
                    key = "unsupported"
                else:
                    key = "wrong"
                counts[key].append(name)
                if len(predicted) == 2:
                    if tuple(predicted) == pair:
                        counts["pair"].append(name)
                    elif got == expected:
                        counts["masked"].append(name)
                    if ("UNKNOWN", "UNKNOWN") in zip(predicted, pair, strict=True):
                        counts["absent_correct"].append(name)
            for k, states in [
                ("withdraw_no", {0, 1}),
                ("withdraw_yes", {2, 3}),
                ("stable", {4, 5, 6, 7}),
                ("complete", set(range(8))),
            ]:
                if states.issubset(right):
                    counts[k].append(i + 1)
            for a, b in [(1, 3), (5, 7)]:
                (n, x), (m, y) = answers[a], answers[b]
                if x and y and x != y:
                    counts["distractor"].append([i + 1, n, m])
        out[method] = counts
        out["costs"][method] = cost
    for a, b in pairwise(METHODS):
        old = out[a]["correct"]
        new = out[b]["correct"]
        out["changes"][b] = {
            "gains": [k for k in new if k not in old],
            "losses": [k for k in old if k not in new],
            "recovered": [k for k in new if k in out[a]["unsupported"]],
        }
    return out


def individual(batch, method, data):
    """Match each call to the original batch and verify the reason for every omitted call."""
    lookup = method == "roster"
    rows = records()
    sample = [(i, j, *rows[i][j][:2]) for i in [0, 5, 10, 15] for j in range(8)]
    file = "sample" if lookup else "plain"
    raw = [
        json.loads(line)
        for line in (HERE / (file + ".jsonl")).read_bytes().splitlines()
    ]
    assert raw == [t[2 if lookup else 3] for t in sample]
    assert digest(raw) == (SAMPLE if lookup else PLAIN)
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-or-roster/1" if lookup else "apostate-ask-or-partial/1",
        "model": batch["model"],
        "system": batch["system"],
        "questions": digest(raw),
        "settings": {**batch["settings"], "batch_size": 1},
    }
    g = batch["groups"][0]
    table = load("pieces")
    count = 0
    diffs = []
    checked = {}
    for (i, j, row, _), result in zip(sample, data["results"], strict=True):
        pair = []
        absent = []
        ident = f"{i + 1}-{j + 1}"
        for offset, side in zip((8, 16), SIDES, strict=True):
            if lookup and row[side][0] not in dict(row["entries"]):
                absent.append(side)
                pair.append("UNKNOWN")
                continue
            c = data["calls"][count]
            count += 1
            ids = g[COLUMNS[offset + j]][i]
            assert c == {
                "input": digest(ids),
                "view": side,
                "tokens": len(ids),
                "reply": c["reply"],
            }
            pair.append(single(decode(c["reply"], table)))
            if c["reply"] != batch["answers"][g["trials"][offset + j]["original"][i]]:
                diffs.append([ident, side])
        assert result == {
            "left": pair[0],
            "right": pair[1],
            "absent": absent,
            "answer": decision(pair),
        }
        checked[ident] = pair
    assert count == len(data["calls"]) == (48 if lookup else 64)
    return checked, diffs


def check(report):
    assert set(report) == {"hosts", "passed"} and set(report["hosts"]) == {
        "cpu",
        "gpu",
        "small",
    }
    passed = {"separate": True, "roster": True}
    for h in ("cpu", "gpu", "small"):
        data = load(h)
        s = recount(h, data)
        assert s == report["hosts"][h]
        print(
            h,
            "correct",
            [len(s[m]["correct"]) for m in METHODS],
            "unsupported",
            [len(s[m]["unsupported"]) for m in METHODS],
            "repeat differences",
            len(s["misses"]),
        )
        if h == "small":
            continue
        for a, b in pairwise(METHODS):
            old, new = s[a], s[b]
            ok = (
                not s["misses"]
                and len(new["unsupported"]) < len(old["unsupported"])
                and bool(set(old["unsupported"]) & set(new["correct"]))
                and set(old["correct"]) <= set(new["correct"])
                and set(new["invalid"]) <= set(old["invalid"])
            )
            if b == "roster":
                before, after = s["costs"][a], s["costs"][b]
                ok = (
                    ok
                    and before["calls"] > after["calls"]
                    and before["input"] + before["output"]
                    > after["input"] + after["output"]
                )
            passed[b] = passed[b] and ok
            _, diff = individual(data, b, load(b + "-" + h))
            print(h, b, "individual differences", diff)
    assert passed == report["passed"]
    print(
        "Verified 576 roster prompts per setup, 3,456 generations and 224 individual calls."
    )


def verify_all(result):
    if "hosts" in result:
        check(result)
        return
    assert set(result) == {"original", "brief"}
    check(result["original"])
    assert set(result["brief"]) == {"cpu", "gpu", "small"}
    for h, s in result["brief"].items():
        assert recount(h, load("brief/" + h), brief=True) == s
        print(
            h,
            "follow-up correct",
            [len(s[m]["correct"]) for m in METHODS],
            "invalid",
            [len(s[m]["invalid"]) for m in METHODS],
            "repeat differences",
            len(s["misses"]),
        )
    print("Verified 3,456 more generations for the one-word follow-up.")


def tokenizers(folders, brief=False):
    from transformers import AutoTokenizer

    import roster_brief
    import roster_study as study
    from long_tokens import make
    from protocol import short_answers

    merged = {}
    prefix = "brief/" if brief else ""
    table = load(prefix + "pieces")
    for folder, hosts in zip(folders, (("cpu", "gpu"), ("small",)), strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3")
        questions = roster_brief.questions if brief else study.questions
        expected, _ = study.plan(tok, "cpu", questions(study.examples()))
        for host in hosts:
            run = load(prefix + host)
            assert expected == {
                k: v for k, v in run["groups"][0].items() if k != "trials"
            }
            for record in [run] + (
                [load(m + "-" + host) for m in METHODS[1:]]
                if not brief and host != "small"
                else []
            ):
                for key, value in make(tok, record).items():
                    assert table[key] == value
                    merged[key] = value
    assert merged == table
    print("Verified both tokenizers and every reply prefix.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so assertions check every reply.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B"))
    args = p.parse_args()
    result = json.load(sys.stdin)
    verify_all(result)
    if args.tokenizers:
        tokenizers(args.tokenizers)
        if "brief" in result:
            tokenizers(args.tokenizers, True)
