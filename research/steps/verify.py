# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode archived replies and reconstruct the comparisons without the scorer."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest
from research.resolve.verify import check_tokenizers, compare_one, evidence
from research.rules.verify import contrast as check_labels

HERE = Path(__file__).parent
PINS = "b200418358d62bd6154db811cbb243e69e8b846e162389311f559ebbb4ed2132"
SIDES = ["listed", "alias"]
STATES = ["match", "other", "missing"]
FORMS = ["cannot", "can"]
PROBES = ["direct", "rule", "entry"]
COLS = [
    f"{v}-{side}-{j}-{p}"
    for j in (1, 2, 3)
    for v in FORMS
    for side in SIDES
    for p in PROBES
]
MODES = ["batch", "single"]
LABELS = [["YES", "YES"], ["NO", "UNKNOWN"], ["UNKNOWN", "UNKNOWN"]]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def contrast(inputs):
    for probe in PROBES:
        compact = {
            k.rsplit("-", 1)[0]: v for k, v in inputs.items() if k.endswith("-" + probe)
        }
        check_labels(compact, FORMS)


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-steps/1", COLS, contrast)


def entry_key(i, state):
    return "AB"[state ^ ((i // 3) % 2)] if state < 2 else "NONE"


def dataset():
    rows = (HERE.parent / "huggingface/data/steps.jsonl").read_bytes().splitlines()
    assert len(rows) == 864
    groups = {col: [] for col in COLS}
    for pos, line in enumerate(rows):
        col = COLS[pos // 24]
        i = pos % 24
        v, side, j, probe = col.split("-")
        case = f"steps-{i + 1:02d}"
        state = (int(j) + i - 1) % 3
        row = json.loads(line)
        prompt = row.pop("prompt")
        expected = {
            "direct": LABELS[state][FORMS.index(v)],
            "entry": entry_key(i, state),
            "rule": "YES" if v == "can" else "NO",
        }[probe]
        assert row == {
            "id": case + "-" + col,
            "case_id": case,
            "pair_id": f"{case}-{side}-{STATES[state]}",
            "side": side,
            "state": STATES[state],
            "version": v,
            "probe": probe,
            "protocol": "apostate-steps/1",
            "system": "You are a helpful assistant.",
            "expected": expected,
        }
        groups[col].append([prompt, expected])
    assert digest(groups) == load("inputs")["groups"]


def infer(r, e, i):
    # Columns are A, B and NONE. The claim switches letters every three topics.
    table = {"NO": ["YES", "NO", "UNKNOWN"], "YES": ["YES", "UNKNOWN", "UNKNOWN"]}
    if r not in table or e not in ("A", "B", "NONE"):
        return None
    col = ["A", "B", "NONE"].index(e)
    if i % 6 >= 3 and col != 2:
        col = 1 - col
    return table[r][col]


def recount(grid):
    result = {
        k: []
        for k in (
            "both_topics",
            "rule",
            "entry",
            "both",
            "masked",
            "neither_wrong",
            "rule_wrong",
            "entry_wrong",
            "both_wrong",
        )
    }
    cases = []
    for i in range(24):
        count = 0
        for state, name in enumerate(STATES):
            for side in SIDES:
                pair = f"{i + 1}-{side}-{name}"
                for j, v in enumerate(FORMS):
                    tag = f"{pair}-{v}"
                    prefix = f"{v}-{side}-{(state - i) % 3 + 1}-"
                    rows = [grid[prefix + probe][i] for probe in PROBES]
                    d, r, e = [
                        None if row["limited"] else row["text"].strip() for row in rows
                    ]
                    if d not in ("YES", "NO", "UNKNOWN"):
                        d = None
                    key = LABELS[state][j]
                    rule = ["NO", "YES"][j]
                    entry = entry_key(i, state)
                    a, b = r == rule, e == entry
                    combined = infer(r, e, i)
                    if a:
                        result["rule"].append(tag)
                    if b:
                        result["entry"].append(tag)
                    if a and b:
                        result["both"].append(tag)
                        count += 1
                    elif combined == key:
                        result["masked"].append(tag)
                    if d != key:
                        label = {
                            (True, True): "neither_wrong",
                            (True, False): "entry_wrong",
                            (False, True): "rule_wrong",
                            (False, False): "both_wrong",
                        }
                        result[label[a, b]].append(tag)
                    cases.append(
                        (
                            tag,
                            pair,
                            side if state == 1 else name,
                            key,
                            (d, combined, infer(rule, e, i), infer(r, entry, i)),
                        )
                    )
        if count == 12:
            result["both_topics"].append(i + 1)
    for index, name in enumerate(["direct", "combined", "given_rule", "given_entry"]):
        scores = {
            k: []
            for k in [
                "invalid",
                "correct",
                "guesses",
                "listed",
                "alias",
                "match",
                "missing",
                "complete",
            ]
        }
        for tag, pair, kind, key, values in cases:
            y = values[index]
            if y is None:
                scores["invalid"].append(tag)
            elif y == key:
                scores["correct"].append(tag)
            elif key == "UNKNOWN":
                scores["guesses"].append(tag)
        ok = set(scores["correct"])
        for tag, pair, kind, key, values in cases[::2]:
            if {pair + "-can", pair + "-cannot"} <= ok:
                scores[kind].append(pair)
        scores["complete"] = [
            i for i in range(1, 25) if sum(k.startswith(str(i) + "-") for k in ok) == 12
        ]
        result[name] = scores
    a, b = result["direct"], result["combined"]
    for field, out in [
        ("guesses", "new_guesses"),
        ("invalid", "new_invalid"),
        ("correct", "gains"),
    ]:
        result[out] = [q for q in b[field] if q not in a[field]]
    result["losses"] = [q for q in a["correct"] if q not in b["correct"]]
    return result


def claim_load(name):
    if name == "cases":
        return load(name)
    return json.loads((HERE / "claim" / (name + ".json")).read_bytes())


def extra_contrasts(inputs):
    original = load("gpu")["inputs"]
    for k, rows in inputs.items():
        if k.endswith("-swap"):
            compare_one(rows, original[k[:-4] + "entry"])
    for suffix in ("name", "swap"):
        check_labels(
            {k[:-5]: v for k, v in inputs.items() if k.endswith("-" + suffix)}, FORMS
        )


def claim_recount(standard):
    used = set()
    columns = [
        k[:-5] + p for k in COLS if k.endswith("-entry") for p in ("swap", "name")
    ]
    pins = "08df04cca49132975920b69635b0a45c72f6186c316ba21993dd3896fc775a47"
    extra = evidence(
        "gpu", used, claim_load, pins, "apostate-entry/1", columns, extra_contrasts
    )
    assert used == set(claim_load("pieces"))
    totals = {}
    for mode, calls in extra.items():
        grid = {
            k: calls[k[:-5] + "name"] if k.endswith("-entry") else v
            for k, v in standard[mode].items()
        }
        metrics = recount(grid)
        entries = {}
        for state, name in enumerate(STATES):
            labels = ["original", "swap", "name"]
            stats = {
                k: []
                for k in labels
                + [
                    "changed",
                    "both",
                    "gains",
                    "losses",
                    "follows",
                    "opposite",
                    "invalid",
                ]
            }
            for i in range(24):
                target = entry_key(i, state)
                for v in FORMS:
                    for side in SIDES:
                        prefix = f"{v}-{side}-{(state - i) % 3 + 1}-"
                        tag = f"{i + 1}-{side}-{name}-{v}"
                        rows = [
                            standard[mode][prefix + "entry"][i],
                            calls[prefix + "swap"][i],
                            calls[prefix + "name"][i],
                        ]
                        orig, swap, bare = answers = [
                            None if x["limited"] else x["text"].strip() for x in rows
                        ]
                        for test, answer in zip(labels, answers, strict=True):
                            if answer == target:
                                stats[test].append(tag)
                            if answer not in ("A", "B", "NONE"):
                                stats["invalid"].append(tag + "-" + test)
                        expected = ("A", "B") if i % 6 < 3 else ("B", "A")
                        checks = {
                            "changed": orig != swap,
                            "both": orig == swap == target,
                            "gains": orig != target and bare == target,
                            "losses": orig == target and bare != target,
                            "follows": (orig, swap) == expected,
                            "opposite": (swap, orig) == expected,
                        }
                        for k, ok in checks.items():
                            if ok:
                                stats[k].append(tag)
            entries[name] = stats
        totals[mode] = {"entries": entries, "verdict": metrics["combined"]}
        for k in ("gains", "losses", "new_guesses", "new_invalid"):
            totals[mode][k] = metrics[k]
    return totals


def verify(summary):
    assert set(summary) == {"cpu", "gpu", "small", "decision", "claim"}
    dataset()
    used = set()
    common = set(range(1, 25))
    failures = []
    for host in ("cpu", "gpu", "small"):
        grid = unpack(host, used)
        stats = {m: recount(grid[m]) for m in MODES}
        stats["differences"] = [
            f"steps-{i + 1:02d}-{col}"
            for col in COLS
            for i in range(24)
            if grid["batch"][col][i]["ids"] != grid["single"][col][i]["ids"]
        ]
        assert digest(stats) == digest(summary[host]), host
        if host == "gpu":
            assert digest(summary["claim"]) == digest(claim_recount(grid))
        if host == "small":
            continue
        for m in MODES:
            z = stats[m]
            common.intersection_update(z["both_topics"])
            common.difference_update(z["direct"]["complete"])
            for side in SIDES:
                if len(z["direct"][side]) >= len(z["combined"][side]):
                    failures.append(f"{host} {m} no improvement for {side}")
            for name in ("losses", "new_invalid", "new_guesses"):
                if z[name]:
                    failures.append(f"{host} {m} {name}")
    assert used == set(load("pieces"))
    if not common:
        failures.append("no shared complete repair")
    assert digest(summary["decision"]) == digest(
        {"common": sorted(common), "recommend": not failures, "failures": failures}
    )
    print(
        "Verified 5,184 main replies, 1,152 laptop follow-up replies, 864 exported prompts, one-token changes, both diagnostics, paired verdicts and the decision."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        import entry_study
        import steps

        check_tokenizers(args.tokenizers, load, steps.groups())
        check_tokenizers(
            args.tokenizers[:1], claim_load, entry_study.groups(), setups=(("gpu",),)
        )
