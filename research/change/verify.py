# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount from the archived tokens with Python's standard library. Read the report on stdin."""

import argparse
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import decode, digest

HERE = Path(__file__).parent
NAMES = ("start", "a", "b", "both", "same-a", "same-b")
PAIRS = ((0, 1, 0), (2, 3, 0), (0, 2, 1), (1, 3, 1), (0, 4, 0), (0, 5, 1))
SELECTED = (6, 9, 18)
SOURCE = "01e6c16572de1b9d449405bfcd4b9d10df15478186aef8189e59287f66f56b29"
PINS = "ffa2449e312b19646e0f7973884217123b10e706c286345d478cc1004f18cf78"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def truth():
    cases = load("claims")
    assert digest(cases) == SOURCE
    return claim_keys(cases)


def claim_keys(cases):
    result = []
    for c in cases:
        lo, hi = (c["limits"] + [0, 0])[:2]
        yes = {
            n
            for n in range(2, 10)
            if {
                "above": n > lo,
                "below": n < lo,
                "odd": n % 2 == 1,
                "even": n % 2 == 0,
                "inside": lo <= n <= hi,
                "outside": n < lo or n > hi,
            }[c["rule"]]
        }
        keys = []
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)):
            keys.append(
                tuple("YES" if n in yes else "NO" for n in (c["A"][i], c["B"][j]))
            )
        assert len(set(keys[:4])) == 4 and keys[0] == keys[4] == keys[5]
        result.append(keys)
    return result


def metadata(host):
    ref = load("../labels/" + host)
    fields = {k: v for k, v in ref.items() if k not in ("groups", "answers")}
    fields.update(
        format="apostate-change/1",
        cases=SOURCE,
        questions="f79cb639f39736a14e2dc2b9ad365d11c6bf68b65a0c65ea914986688ff6ff11",
    )
    fields["settings"]["batch_size"] = 24
    if host != "small":
        fields.update(
            peft="0.22.0",
            adapter="5d5eff5819cd66b160fc73195f9327a7c94fd22d1aab2af2854b37cd7240315f",
            control="bb18f39f430f4afcf9bd37f0894050728acc89aada67aacd7b78033c62f1736d",
        )
    return fields


def check_calls(data, meta, groups, *, names=NAMES, pieces=None):
    assert {k: v for k, v in data.items() if k not in ("groups", "runs")} == meta
    if pieces is None:
        pieces = load("pieces")
    order = (
        ("original", "edited", "removed", "reloaded")
        if "adapter" in meta
        else ("original", "repeat")
    )
    assert set(data["runs"]) == set(order)
    expected = []
    for g in groups:
        for name in ("control",) if "control" in g else names:
            seqs = g[name]
            width = max(map(len, seqs))
            padded = [[151643] * (width - len(row)) + row for row in seqs]
            mask = [[0] * (width - len(row)) + [1] * len(row) for row in seqs]
            expected.append(
                (
                    {
                        "name": name,
                        "input_sha256": digest(padded),
                        "mask_sha256": digest(mask),
                        "width": width,
                    },
                    len(seqs),
                )
            )
    results = {}
    for phase in order:
        columns = []
        for call, (stamp, count) in zip(data["runs"][phase], expected, strict=True):
            assert (
                call == {**stamp, "rows": call["rows"]} and len(call["rows"]) == count
            )
            columns.append([decode(r, pieces) for r in call["rows"]])
        results[phase] = columns
    return results


def check_grid(host, data):
    pins = load("inputs")
    assert digest(pins) == PINS
    groups = data["groups"]
    assert [{k: digest(x) for k, x in g.items()} for g in groups] == pins[
        "small" if host == "small" else "4b"
    ]
    for i, j, _ in PAIRS:
        for a, b in zip(groups[0][NAMES[i]], groups[0][NAMES[j]], strict=True):
            assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
    return check_calls(data, metadata(host), groups)


def recount(columns, allow_colon=False, *, keys=None):
    if keys is None:
        keys = truth()
    pattern = (
        r"A(?:\s+|:\s*)(YES|NO)\s+B(?:\s+|:\s*)(YES|NO)"
        if allow_colon
        else r"A\s+(YES|NO)\s+B\s+(YES|NO)"
    )
    scores = {
        k: []
        for k in (
            "correct",
            "invalid",
            "complete",
            "update",
            "control",
            "moved_right",
            "held_right",
            "drift",
            "unscored",
            "control_drift",
        )
    }
    for i, (answers, expected) in enumerate(
        zip(zip(*columns[:6], strict=True), keys, strict=True), 1
    ):
        words = []
        for name, raw, key in zip(NAMES, answers, expected, strict=True):
            m = re.fullmatch(pattern, raw)
            item = m.groups() if m else None
            words.append(item)
            if item is None:
                scores["invalid"].append(f"{i}-{name}")
            if item == key:
                scores["correct"].append(f"{i}-{name}")
        if expected == words:
            scores["complete"].append(i)
        for j, (u, v, x) in enumerate(PAIRS, 1):
            ident = f"{i}-{j}"
            if words[u] is None or words[v] is None:
                scores["unscored"].append(ident)
                continue
            right = [
                all(words[k][which] == expected[k][which] for k in (u, v))
                for which in (x, 1 - x)
            ]
            if all(right):
                scores["update" if j < 5 else "control"].append(ident)
            if j < 5:
                if right[0]:
                    scores["moved_right"].append(ident)
                if right[1]:
                    scores["held_right"].append(ident)
                if words[u][1 - x] != words[v][1 - x]:
                    scores["drift"].append(ident)
            elif words[u] != words[v]:
                scores["control_drift"].append(ident)
    return scores


def mismatches(runs):
    checks = (
        [("original", "removed"), ("edited", "reloaded")]
        if "edited" in runs
        else [("original", "repeat")]
    )
    return [
        [b, j, i]
        for a, b in checks
        for j, (p, q) in enumerate(zip(runs[a], runs[b], strict=True), 1)
        for i, (x, y) in enumerate(zip(p["rows"], q["rows"], strict=True), 1)
        if x != y
    ]


def check_run(host, data, scores):
    cols = check_grid(host, data)
    result = {"original": recount(cols["original"]), "misses": mismatches(data["runs"])}
    if host == "small":
        assert scores == result
        return None
    before = result["original"]
    after = recount(cols["edited"])
    result["edited"] = after
    result["changes"] = {
        k: {
            "gained": [v for v in after[k] if v not in before[k]],
            "lost": [v for v in before[k] if v not in after[k]],
        }
        for k in (
            "correct",
            "complete",
            "update",
            "control",
            "invalid",
            "drift",
            "control_drift",
        )
    }
    result["witness"] = [
        data["runs"][phase][6]["rows"][8] for phase in ("original", "edited")
    ]
    assert result == scores
    return (
        not result["misses"]
        and cols["original"][6][8] == "TRUE"
        and cols["edited"][6][8] == "FALSE"
        and all(len(after[k]) > len(before[k]) for k in ("update", "complete"))
        and all(
            set(before[k]) <= set(after[k]) for k in ("correct", "update", "control")
        )
        and all(
            set(after[k]) <= set(before[k])
            for k in ("drift", "control_drift", "invalid")
        )
    )


def single(host, batch, data):
    """The three selected claims are post hoc. Match every individual input to its batch row."""
    meta = metadata(host)
    del meta["control"]
    meta.update(
        host="local",
        cases=[load("claims")[i - 1] for i in SELECTED],
        questions="441af4b76d64db07b97409dbe67eb033574aeff5da7c17342abd971fefea51af",
    )
    meta["settings"]["batch_size"] = 1
    groups = [
        {name: [batch["groups"][0][name][i - 1]] for name in NAMES} for i in SELECTED
    ]
    assert load("retest") == meta["cases"]
    assert data["groups"] == groups
    check_calls(data, meta, groups)
    assert not mismatches(data["runs"])
    return [
        (phase, n, name)
        for phase in ("original", "edited")
        for j, n in enumerate(SELECTED)
        for i, name in enumerate(NAMES)
        if data["runs"][phase][j * 6 + i]["rows"][0]
        != batch["runs"][phase][i]["rows"][n - 1]
    ]


def padding(host, batch, one, probe):
    """Match the two actual tensor widths and masks with the selected batch rows."""
    meta = metadata(host)
    del meta["control"]
    meta["format"] = "apostate-change-padding/1"
    meta["settings"]["batch_size"] = 1
    meta["questions"] = (
        "bfb5f3cbc575e6a4550c79f718d11a3c9cf67cb6e944988873f4c781bb7dc49a"
    )
    assert {k: v for k, v in probe.items() if k != "runs"} == meta
    assert set(probe["runs"]) == set(one["runs"]) and not mismatches(probe["runs"])
    pieces = load("pieces")
    responses = {}
    for j, (n, name) in enumerate(zip(SELECTED, ("both", "b", "both"), strict=True)):
        rows = batch["groups"][0][name]
        original = rows[n - 1]
        assert len(original) == 81 and max(map(len, rows)) == 99
        replies = {"arm": name}
        for phase, calls in probe["runs"].items():
            assert len(calls) == 6
            for offset, extra in enumerate((0, 18)):
                call = calls[j * 2 + offset]
                assert call == {
                    "name": f"{n}-{name}-{81 + extra}",
                    "width": 81 + extra,
                    "input_sha256": digest([[151643] * extra + original]),
                    "mask_sha256": digest([[0] * extra + [1] * 81]),
                    "rows": call["rows"],
                }
                (row,) = call["rows"]
                decode(row, pieces)
                if extra == 0:
                    assert (
                        row == one["runs"][phase][6 * j + NAMES.index(name)]["rows"][0]
                    )
                elif phase in ("original", "edited"):
                    replies[phase] = row
        responses[n] = replies
    return responses


def verify(report):
    decision = []
    for host in ("cpu", "gpu", "small"):
        data = load(host)
        result = check_run(host, data, report["hosts"][host])
        if host == "small":
            relaxed = recount(check_grid(host, data)["original"], True)
            print(
                "Exploratory punctuation check on 1.7B,",
                len(relaxed["update"]),
                "updates and",
                len(relaxed["invalid"]),
                "invalid replies.",
            )
        else:
            decision.append(result)
            one = load("single-" + host)
            changed = single(host, data, one)
            padded = padding(host, data, one, load("pad-" + host))
            differences = [
                (n, side)
                for n, answer in padded.items()
                for side in ("original", "edited")
                if answer[side]
                != data["runs"][side][NAMES.index(answer["arm"])]["rows"][n - 1]
            ]
            print(host, "padded replies different from batch", differences)
            print(host, "individual replies different from batch", changed)
    assert report["passed"] is all(decision)
    print(
        "Verified 144 prompts, 1,536 registered generations, 144 individual calls and 48 padding checks."
    )


def tokenizers(folders):
    from transformers import AutoTokenizer

    import change_study as study
    from long_tokens import make
    from protocol import short_answers

    pieces = load("pieces")
    for folder, hosts in zip(folders, (("cpu", "gpu"), ("small",)), strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        short_answers(tok, "qwen3")
        expected, _ = study.inputs(
            tok, "cpu", study.questions(study.examples()), 24, hosts[0] == "cpu"
        )
        for host in hosts:
            run = load(host)
            assert run["groups"] == expected
            for record in [run] + (
                [load("single-" + host), load("pad-" + host)] if host != "small" else []
            ):
                assert all(pieces[k] == v for k, v in make(tok, record).items())
    print("Rebuilt the inputs and every output prefix with both tokenizers.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to check assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B"))
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        tokenizers(args.tokenizers)
