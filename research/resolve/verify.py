# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independently verify and recount a report from stdin using saved tokens."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.names import verify as earlier
from research.once.verify import decode, digest

HERE = Path(__file__).parent
PINS = "da0f7490038d64e1245e7eac63ef09f5dd723be7030d50cffeea3ab11c0e7c66"
PEOPLE = [
    "Tom",
    "Anna",
    "Joy",
    "Peter",
    "Mark",
    "James",
    "Henry",
    "Dean",
    "Adam",
    "George",
    "Louis",
    "Laura",
    "Harry",
    "Luke",
    "Beth",
    "Ted",
    "Jim",
    "Anne",
    "Ali",
    "Ruby",
    "Hope",
    "Bill",
    "Maria",
    "Frank",
]
KINDS = ["change", "same"]
SIDES = ["left", "right"]
PROBES = ["direct", "who", "a", "b"]
WORDS = ["YES", "NO", "UNKNOWN"]
MODES = ["batch", "single"]
COLS = [f"{k}-{s}-{p}" for k in KINDS for s in SIDES for p in PROBES]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def compare_one(a, b):
    for x, y in zip(a, b, strict=True):
        assert sum(u != v for u, v in zip(x, y, strict=True)) == 1


def contrasts(inputs):
    for kind in KINDS:
        for probe in PROBES:
            compare_one(
                inputs[kind + "-left-" + probe], inputs[kind + "-right-" + probe]
            )
        for side in SIDES:
            col = f"{kind}-{side}-"
            for probe in ("a", "b"):
                compare_one(inputs[col + "direct"], inputs[col + probe])


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-resolve/1", COLS, contrasts)


def evidence(host, used, load, checksum, schema, cols, check):
    data = load(host)
    pins = load("inputs")
    assert digest(pins) == checksum and digest(load("cases")) == pins["cases"]
    prior = earlier.load(host + "-new")
    meta = {
        k: v
        for k, v in prior.items()
        if k not in ("inputs", "runs", "answers", "edit", "section")
    }
    meta.update(format=schema, questions=pins["groups"], modes=MODES)
    assert {
        k: v for k, v in data.items() if k not in ("inputs", "runs", "answers")
    } == meta
    inputs = data["inputs"]
    seed = pins["small" if host == "small" else "4b"]
    assert {k: digest(rows) for k, rows in inputs.items()} == seed
    check(inputs)
    answers = data["answers"]
    assert len({digest(a) for a in answers}) == len(answers)
    pieces = load("pieces")
    for a in answers:
        decode(a, pieces)
        used.update(map(str, a["ids"]))
    assert set(data["runs"]) == set(MODES)
    seen = set()
    out = {}
    for mode, calls in data["runs"].items():
        assert set(calls) == set(cols)
        out[mode] = {}
        for col, refs in calls.items():
            assert len(refs) == 24 and all(
                type(j) is int and 0 <= j < len(answers) for j in refs
            )
            seen.update(refs)
            out[mode][col] = [answers[j] for j in refs]
    assert seen == set(range(len(answers)))
    return out


def recount(grid):
    # Reconstruct the label schedule and select a candidate independently of the prompt builder.
    metrics = {
        k: []
        for k in [
            "identity",
            "bad_name",
            "wrong_name_right",
            "gains",
            "losses",
            "new_guesses",
            "new_invalid",
            "invalid",
            "guesses",
            "changed_fact",
        ]
    }
    errors = metrics["errors"] = {
        k: [] for k in ["both_right", "name_only", "fact_only", "neither"]
    }
    correct = {k: [] for k in ["direct", "supplied", "chosen", "joint"]}

    decisions = []

    def value(col, i):
        row = grid[col][i]
        return "" if row["limited"] else row["text"].strip()

    def fact(col, i):
        text = value(col, i)
        return text if text in WORDS else ""

    for i in range(24):
        names = [PEOPLE[i], PEOPLE[(i + 1) % 24]]
        for kind in KINDS:
            for j, side in enumerate(SIDES):
                prefix = f"{kind}-{side}-"
                tag = prefix + str(i + 1)
                offset = (j ^ (i // 3 % 2)) if kind == "change" else i // 3
                key = WORDS[(i + offset) % 3]
                old = fact(prefix + "direct", i)
                name = value(prefix + "who", i)
                candidate = [fact(prefix + probe, i) for probe in ["a", "b"]]
                got = candidate[names.index(name)] if name in names else ""
                decisions.append((key, old, got))
                named = name == names[j]
                supplied = candidate[j] == key
                if named:
                    metrics["identity"].append(tag)
                if name not in names:
                    metrics["bad_name"].append(tag)
                if old == key:
                    correct["direct"].append(tag)
                else:
                    errors[
                        ["neither", "fact_only", "name_only", "both_right"][
                            2 * named + supplied
                        ]
                    ].append(tag)
                if supplied:
                    correct["supplied"].append(tag)
                if got == key:
                    correct["chosen"].append(tag)
                    if old != key:
                        metrics["gains"].append(tag)
                    if named:
                        correct["joint"].append(tag)
                    else:
                        metrics["wrong_name_right"].append(tag)
                elif old == key:
                    metrics["losses"].append(tag)
                if not got:
                    metrics["invalid"].append(tag)
                    if old:
                        metrics["new_invalid"].append(tag)
                if key == "UNKNOWN" and got in ("YES", "NO"):
                    metrics["guesses"].append(tag)
                    if old not in ("YES", "NO"):
                        metrics["new_guesses"].append(tag)
            for letter in ("a", "b"):
                if fact(f"{kind}-left-{letter}", i) != fact(
                    f"{kind}-right-{letter}", i
                ):
                    metrics["changed_fact"].append(f"{kind}-{letter}-{i + 1}")
    metrics["by_key"] = {}
    for pos, method in enumerate(["direct", "chosen"], 1):
        metrics["by_key"][method] = {
            key: {
                word or "invalid": sum(
                    d[0] == key and d[pos] == word for d in decisions
                )
                for word in [*WORDS, ""]
            }
            for key in WORDS
        }
    for method, rows in correct.items():
        scores = metrics[method] = {"correct": rows}
        for k in KINDS:
            scores[k] = [
                j
                for j in range(1, 25)
                if {f"{k}-left-{j}", f"{k}-right-{j}"} <= set(rows)
            ]
        scores["complete"] = sorted(set(scores["change"]) & set(scores["same"]))
    return metrics


def verify(summary):
    assert set(summary) == {"cpu", "gpu", "small", "decision"}
    common = set(range(1, 25))
    used = set()
    failures = []
    for host in ("cpu", "gpu", "small"):
        runs = unpack(host, used)
        metrics = {m: recount(calls) for m, calls in runs.items()}
        metrics["differences"] = [
            f"{c}-{i + 1}"
            for c in COLS
            for i in range(24)
            if runs["single"][c][i]["ids"] != runs["batch"][c][i]["ids"]
        ]
        assert digest(metrics) == digest(summary[host]), host
        if host == "small":
            continue
        for mode in MODES:
            r = metrics[mode]
            a, b = r["direct"], r["chosen"]
            common &= set(b["change"]) - set(a["change"])
            prefix = f"{host} {mode} "
            if len(a["change"]) >= len(b["change"]):
                failures.append(prefix + "no improvement on change pairs")
            if not set(b["same"]) >= set(a["same"]):
                failures.append(prefix + "lost same-answer pair")
            for key in ["losses", "new_guesses", "new_invalid", "wrong_name_right"]:
                if r[key]:
                    failures.append(prefix + key)
    if not common:
        failures.append("no common repair")
    assert used == set(load("pieces"))
    assert digest(summary["decision"]) == digest(
        {"common": sorted(common), "recommend": not failures, "failures": failures}
    )
    print(
        "Verified 2,304 generations, both layouts, all verdicts, identities, error groups and the decision."
    )


def tokenizers(paths):
    import resolve

    check_tokenizers(paths, load, resolve.groups())


def check_tokenizers(paths, load, groups, *, setups=(("cpu", "gpu"), ("small",))):
    from transformers import AutoTokenizer

    from long_tokens import make
    from opinion_study import unpad
    from protocol import SYSTEM, short_answers
    from run import batches

    assert digest(groups) == load("inputs")["groups"]
    for folder, hosts in zip(paths, setups, strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3")
        for size in (1, 24):
            ids = {
                col: [
                    ids
                    for b in batches(tok, "cpu", SYSTEM, [q for q, k in pairs], size)
                    for ids in unpad(b)
                ]
                for col, pairs in groups.items()
            }
            for h in hosts:
                data = load(h)
                assert data["inputs"] == ids
                assert all(
                    load("pieces")[k] == v
                    for k, v in make(tok, data["answers"]).items()
                )
    print(
        "Verified all single and batch inputs and answer bytes for",
        len(setups),
        "tokenizer(s).",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        tokenizers(args.tokenizers)
