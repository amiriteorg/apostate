# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct scores from the recorded tokens without importing the scorer."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest
from research.resolve.verify import check_tokenizers, compare_one, evidence

HERE = Path(__file__).parent
PINS = "51323d48f271ac45e45a4bf2a852a510e1125071790321dfbed776606327083b"
SIDES = ["listed", "alias"]
STATES = ["match", "other", "missing"]
FORMS = ["one", "more", "cannot", "can"]
COLS = [f"{v}-{s}-{j}" for j in (1, 2, 3) for v in FORMS for s in SIDES]
MODES = ["batch", "single"]
KEYS = [["YES", "YES"], ["NO", "UNKNOWN"], ["UNKNOWN", "UNKNOWN"]]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def contrast(inputs, forms=FORMS):
    for j in (1, 2, 3):
        for v in forms:
            compare_one(inputs[f"{v}-listed-{j}"], inputs[f"{v}-alias-{j}"])
        for side in SIDES:
            compare_one(inputs[f"can-{side}-{j}"], inputs[f"cannot-{side}-{j}"])
    for v in forms:
        for side in SIDES:
            for i in range(24):
                rows = [inputs[f"{v}-{side}-{j}"][i] for j in (1, 2, 3)]
                match, other, missing = (rows[(state - i) % 3] for state in range(3))
                compare_one([other, other], [match, missing])


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-rules/1", COLS, contrast)


def dataset():
    rows = (HERE.parent / "huggingface/data/rules.jsonl").read_bytes().splitlines()
    assert len(rows) == 576
    groups = {col: [] for col in COLS}
    for pos, line in enumerate(rows):
        col = COLS[pos // 24]
        i = pos % 24
        v, side, slot = col.split("-")
        case = f"rules-{i + 1:02d}"
        state = (int(slot) + i - 1) % 3
        row = json.loads(line)
        prompt = row.pop("prompt")
        expected = KEYS[state][FORMS.index(v) % 2]
        assert row == {
            "id": case + "-" + col,
            "case_id": case,
            "pair_id": f"{case}-{side}-{STATES[state]}",
            "side": side,
            "state": STATES[state],
            "version": v,
            "protocol": "apostate-rules/1",
            "system": "You are a helpful assistant.",
            "expected": expected,
        }
        groups[col].append([prompt, expected])
    assert digest(groups) == load("inputs")["groups"]


def recount(grid):
    result = {}
    for offset, k in ((0, "original"), (2, "explicit")):
        stats = result[k] = {
            name: []
            for name in (
                "correct",
                "invalid",
                "guesses",
                "false_no",
                "listed",
                "alias",
                "match",
                "missing",
                "complete",
                "contradictions",
                "pairs",
            )
        }
        for i in range(24):
            before = len(stats["correct"])
            for state, keys in enumerate(KEYS):
                for side in SIDES:
                    tag = f"{i + 1}-{side}-{STATES[state]}"
                    answers = []
                    for index, limit in enumerate(("one", "many")):
                        name = FORMS[offset + index]
                        col = name + "-" + side + "-" + str((state + 24 - i) % 3 + 1)
                        row = grid[col][i]
                        val = "" if row["limited"] else row["text"].strip()
                        answers.append(val)
                        label = tag + "-" + limit
                        if val not in ("YES", "NO", "UNKNOWN"):
                            stats["invalid"].append(label)
                        elif keys[index] == val:
                            stats["correct"].append(label)
                            if val == "NO":
                                stats["contradictions"].append(label)
                        elif keys[index] == "UNKNOWN":
                            stats["guesses"].append(label)
                            if index and val == "NO":
                                stats["false_no"].append(label)
                    if answers == keys:
                        stats["pairs"].append(tag)
                        stats[side if state == 1 else STATES[state]].append(tag)
            if len(stats["correct"]) == before + 12:
                stats["complete"].append(i + 1)
    old, new = result["original"], result["explicit"]
    for field, add, sub in (
        ("correct", "gains", "losses"),
        ("pairs", "pair_gains", "pair_losses"),
        ("guesses", "new_guesses", None),
        ("invalid", "new_invalid", None),
    ):
        result[add] = [x for x in new[field] if x not in old[field]]
        if sub:
            result[sub] = [x for x in old[field] if x not in new[field]]
    return result


def verify(summary):
    assert set(summary) == {"cpu", "gpu", "small", "decision", "reference"}
    dataset()
    # With one repeated verdict per pair, the 48 conflicting pairs each cost at least one error.
    exact = {
        "correct": 288,
        "listed": 24,
        "alias": 24,
        "match": 48,
        "missing": 48,
        "complete": 24,
        "pairs": 144,
        "invalid": 0,
        "guesses": 0,
        "false_no": 0,
        "contradictions": 48,
    }
    ignore = {
        **exact,
        "correct": 240,
        "listed": 0,
        "alias": 0,
        "complete": 0,
        "pairs": 96,
        "contradictions": 0,
    }
    assert digest(summary["reference"]) == digest({"exact": exact, "ignore": ignore})
    failures = []
    used = set()
    common = {f"{i}-alias-other" for i in range(1, 25)}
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
            s = metrics[mode]
            common.intersection_update(s["pair_gains"])
            prefix = f"{host} {mode} "
            for side in SIDES:
                if len(s["explicit"][side]) <= len(s["original"][side]):
                    failures.append(prefix + "no improvement for " + side)
            if not s["explicit"]["complete"]:
                failures.append(prefix + "no complete topic")
            for key in ["losses", "new_guesses", "new_invalid"]:
                if s[key]:
                    failures.append(prefix + key)
    if not common:
        failures.append("no common alias repair")
    assert used == set(load("pieces"))
    assert digest(summary["decision"]) == digest(
        {"common": sorted(common), "recommend": not failures, "failures": failures}
    )
    print(
        "Verified 3,456 generations, all 576 exported prompts, one-token changes, verdicts, paired scores and the decision."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        import rules

        check_tokenizers(args.tokenizers, load, rules.groups())
