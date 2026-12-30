# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount decisions from the token archive and the original sentences. Read JSON on stdin."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import decode, digest
from research.split.verify import grid

HERE = Path(__file__).parent
SOURCE = "33dd4d8c4be8ed143e007a0c641d27f68ec08be476361d9c1cdb010eceabbad9"
CASES = "d28b5939308b3099b694eb3cfa059a336d2006064072cc19a9465c40784a4d5a"
QUESTIONS = "670451fe71c99bd056c9016329bb08ba92dfd5162dbd8c29f7a911aa2c676bfe"
PINS = "d8dc8b79c5885d7b604dda5e53cbe651976f2f6cafee931b60a44d1d53a441a7"
SAMPLE = "a3976921aa722f7d7c7f6b3b001604e7a44940dd3c1fd754b55bd2104c94d1ac"
SWAPPED = "f6b303dda00704c107d1eec401a93b4e5a0471f6b92c51bf29380fc7b01dc683"
METHODS = ("direct", "reverse", "joint", "swapped", "separate")
COLUMNS = [
    v + "-" + str(i) for v in (*METHODS[:4], "left", "right") for i in range(1, 5)
]
WORDS = ("NO", "YES")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def truth():
    scenes = load("scenes")
    assert len(scenes) == 12 and digest(scenes) == SOURCE
    result = {}
    for i, c in enumerate(scenes, 1):
        for form in ("literal", "reworded"):
            seen = []
            for j, text in enumerate(c["notes"], 1):
                # Determine the two keys by matching the full literal sentences.
                sentences = [s + "." for s in text[:-1].split(". ")]
                assert len(sentences) == 5
                pair = tuple(WORDS[x[0] in sentences] for x in c["claims"])
                assert list(pair) == c["keys"][j - 1] and not any(
                    x[1] in text for x in c["claims"]
                )
                seen.append(pair)
                result[f"{i}-{form}-{j}"] = pair
            assert set(seen) == set(product(WORDS, repeat=2))
    assert len(result) == 96
    return result


def two(words, reverse):
    pair = words.split()
    if len(pair) != 2 or not all(w in WORDS for w in pair):
        return (None, None)
    if reverse:
        pair.reverse()
    return tuple(pair)


def single(w):
    return w if w in WORDS else None


def decision(pair):
    return None if None in pair else WORDS["YES" in pair]


def decode_run(host, data):
    fields = load("../labels/" + host)
    del fields["answers"], fields["groups"]
    fields.update(format="apostate-everyday/1", cases=CASES, questions=QUESTIONS)
    fields["settings"]["batch_size"] = 24
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == fields
    pins = load("inputs")
    assert digest(pins) == PINS
    labels, misses = grid(host, data, pins, load("pieces"), COLUMNS, (8, 8, 4, 4))
    g = data["groups"][0]
    for group in (COLUMNS[:8], COLUMNS[8:16], COLUMNS[16:20], COLUMNS[20:]):
        for row in zip(*(g[k] for k in group), strict=True):
            assert all(sorted(seq) == sorted(row[0]) for seq in row)
    records = {}
    costs = {m: {"calls": 0, "input": 0, "output": 0} for m in METHODS}
    for idx, name in enumerate(truth()):
        i, state = divmod(idx, 4)
        texts = []
        for k in range(state, 24, 4):
            ref = g["trials"][k]["original"][i]
            texts.append(labels[ref])
            c = costs[METHODS[min(k // 4, 4)]]
            c["calls"] += 1
            c["input"] += len(g[COLUMNS[k]][i])
            c["output"] += len(data["answers"][ref]["ids"])
        direct, reverse, joint, swapped, a, b = texts
        records[name] = [
            single(direct),
            single(reverse),
            two(joint, False),
            two(swapped, True),
            (single(a), single(b)),
        ]
    return records, misses, costs


def delta(ref, candidate):
    return {
        "gained": [n for n in candidate if n not in ref],
        "lost": [n for n in ref if n not in candidate],
    }


def recount(host, data):
    keys = truth()
    raw, misses, costs = decode_run(host, data)
    result = {"costs": costs, "misses": misses, "vs_separate": {}}
    answers = {}
    for j, m in enumerate(METHODS):
        actual = {k: (r[j] if j < 2 else decision(r[j])) for k, r in raw.items()}
        answers[m] = actual
        valid = [k for k, y in keys.items() if actual[k] == decision(y)]
        complete = [
            n[:-2]
            for n in keys
            if n.endswith("-1") and all(n[:-1] + v in valid for v in "1234")
        ]
        counts = {
            "correct": valid,
            "complete": complete,
            "invalid": [k for k in keys if actual[k] is None],
        }
        if j >= 2:
            counts["pair"] = [k for k in keys if raw[k][j] == keys[k]]
            counts["parts"] = [
                k + "-" + side
                for k in keys
                for ix, side in enumerate(("left", "right"))
                if keys[k][ix] == raw[k][j][ix]
            ]
            counts["masked"] = [k for k in valid if raw[k][j] != keys[k]]
        result[m] = counts
    result["flips"] = {
        a: [k for k in keys if {answers[a][k], answers[b][k]} == set(WORDS)]
        for a, b in (("direct", "reverse"), ("joint", "swapped"))
    }
    result["flips"]["parts"] = [
        k
        for k in keys
        if raw[k][2] != raw[k][3] and all(answers[m][k] for m in ("joint", "swapped"))
    ]
    for m in METHODS[:4]:
        result["vs_separate"][m] = {
            k: delta(result["separate"][k], result[m][k])
            for k in ("correct", "invalid", "parts")
            if k in result[m]
        }
    return result


def individual(host, batch, mode, data):
    """Match the actual command to the same 24 first-pass decisions in the archive."""
    separate = mode == "separate"
    flip = mode == "swapped"
    source = HERE / ("swapped.jsonl" if flip else "sample.jsonl")
    sample = [json.loads(line) for line in source.read_bytes().splitlines()]
    assert len(sample) == 24 and digest(sample) == (SWAPPED if flip else SAMPLE)
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-or/1" if separate else "apostate-ask-or-joint/1",
        "model": batch["model"],
        "system": batch["system"],
        "questions": digest(sample),
        "settings": {**batch["settings"], "batch_size": 1},
    }
    g = batch["groups"][0]
    assert (
        host in ("cpu", "gpu")
        and len(data["calls"]) == (48 if separate else 24)
        and len(data["results"]) == 24
    )
    table = load("pieces")
    different = []
    results = {}
    scenes = load("scenes")
    sample_rows = [0, 1, 10, 11, 18, 19]
    for idx in range(24):
        row, j = divmod(idx, 4)
        i = sample_rows[row]
        scene = scenes[i // 2]
        name = (
            f"{i // 2 + 1}-" + ("literal" if i % 2 == 0 else "reworded") + f"-{j + 1}"
        )
        assert sample[idx] == {
            "label": scene["label"],
            "record": scene["notes"][j],
            "left": scene["claims"][int(flip)][i % 2],
            "right": scene["claims"][int(not flip)][i % 2],
        }
        decoded = []
        for view, pos, k in (
            (("left", 2 * idx, 16 + j), ("right", 2 * idx + 1, 20 + j))
            if separate
            else (("both", idx, (12 if flip else 8) + j),)
        ):
            ids = g[COLUMNS[k]][i]
            call = data["calls"][pos]
            assert call == {
                "view": view,
                "input": digest(ids),
                "tokens": len(ids),
                "reply": call["reply"],
            }
            decoded.append(decode(call["reply"], table))
            if batch["answers"][g["trials"][k]["original"][i]] != call["reply"]:
                different.append([name, view])
        pair = tuple(map(single, decoded)) if separate else two(decoded[0], False)
        assert data["results"][idx] == {
            "left": pair[0],
            "right": pair[1],
            "answer": decision(pair),
        }
        results[name] = pair[::-1] if flip else pair
    return results, different


def short(batch, data):
    """Only a valid first YES may suppress a request. Count the calls actually made."""
    records = [
        json.loads(line) for line in (HERE / "records.jsonl").read_bytes().splitlines()
    ]
    assert (
        digest(records)
        == "312bbe4a02d7406f4aa91fb35c7021eb10b418eff9611273abd44cc2033e0592"
    )
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-or-short/1",
        "model": batch["model"],
        "system": batch["system"],
        "questions": digest(records),
        "settings": {**batch["settings"], "batch_size": 1},
    }
    g = batch["groups"][0]
    table = load("pieces")
    scenes = load("scenes")
    n = tokens = 0
    changed = []
    correct = []
    skipped = []
    for index, (key, row, res) in enumerate(
        zip(truth(), records, data["results"], strict=True)
    ):
        i, j = divmod(index, 4)
        scene = scenes[i // 2]
        assert row == {
            "record": scene["notes"][j],
            "label": scene["label"],
            "left": scene["claims"][0][i % 2],
            "right": scene["claims"][1][i % 2],
        }
        parts = []
        for start, name in ((16, "left"), (20, "right")):
            if parts == ["YES"]:
                skipped.append(key)
                break
            c = data["calls"][n]
            n += 1
            ids = g[COLUMNS[start + j]][i]
            assert c == {
                "input": digest(ids),
                "view": name,
                "tokens": len(ids),
                "reply": c["reply"],
            }
            parts.append(single(decode(c["reply"], table)))
            tokens += len(ids) + len(c["reply"]["ids"])
            if c["reply"] != batch["answers"][g["trials"][start + j]["original"][i]]:
                changed.append([key, name])
        answer = "YES" if len(parts) == 1 else decision(tuple(parts))
        assert res == {
            "left": parts[0],
            "right": parts[1] if len(parts) > 1 else None,
            "skipped": len(parts) == 1,
            "answer": answer,
        }
        if answer == decision(scene["keys"][j]):
            correct.append(key)
    assert n == len(data["calls"]) == 192 - len(skipped)
    return {
        "calls": n,
        "tokens": tokens,
        "changed": changed,
        "correct": correct,
        "skipped": skipped,
    }


def check(report):
    assert set(report) == {"hosts", "passed", "transfer"} and set(report["hosts"]) == {
        "cpu",
        "gpu",
        "small",
    }
    passed = transfer = True
    for host in ("cpu", "gpu", "small"):
        data = load(host)
        s = recount(host, data)
        assert s == report["hosts"][host]
        print(
            host,
            "final correct",
            [len(s[m]["correct"]) for m in METHODS],
            "replay differences",
            len(s["misses"]),
        )
        if host == "small":
            continue

        def tokens(m, s=s):
            return sum(s["costs"][m][k] for k in ("input", "output"))

        ref = s["separate"]
        transfer = (
            transfer
            and not s["misses"]
            and all(
                set(ref["correct"]) > set(s[m]["correct"])
                for m in ("direct", "reverse")
            )
        )
        passed = (
            passed
            and not s["misses"]
            and all(
                tokens(m) < tokens("separate")
                and set(ref["parts"]) <= set(s[m]["parts"])
                and set(ref["correct"]) <= set(s[m]["correct"])
                and set(ref["invalid"]) >= set(s[m]["invalid"])
                for m in ("joint", "swapped")
            )
        )
        extra = short(data, load("short-" + host))
        print(
            host,
            "additional answer-only check",
            extra["calls"],
            "calls,",
            len(extra["correct"]),
            "correct. Differences",
            extra["changed"],
        )
        for mode in METHODS[2:]:
            _, diff = individual(host, data, mode, load(mode + "-" + host))
            print(host, mode, "individual call differences", diff)
    assert passed is report["passed"] and transfer is report["transfer"]
    print(
        "Verified 576 requests on three setups, 3,456 generations and 192 individual calls in the registered study."
    )


def tokenizers(folders):
    from transformers import AutoTokenizer

    import everyday_study as study
    from long_tokens import make
    from protocol import short_answers

    pieces = load("pieces")
    table = {}
    for folder, hosts in zip(folders, (("cpu", "gpu"), ("small",)), strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        short_answers(tok, "qwen3")
        expected, _ = study.plan(tok, "cpu", study.questions(study.examples()))
        for host in hosts:
            run = load(host)
            g = run["groups"][0]
            assert expected == {k: v for k, v in g.items() if k != "trials"}
            for record in [run] + (
                [load(m + "-" + host) for m in (*METHODS[2:], "short")]
                if host != "small"
                else []
            ):
                for key, value in make(tok, record).items():
                    assert pieces[key] == value
                    table[key] = value
    assert table == pieces
    print("Verified both tokenizers and every reply prefix.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so assertions check every reply.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B"))
    args = p.parse_args()
    check(json.load(sys.stdin))
    if args.tokenizers:
        tokenizers(args.tokenizers)
