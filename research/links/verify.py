# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount all pairs and controls from saved tokens. Read a proposed report on stdin."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.names import verify as earlier
from research.once.verify import decode, digest

HERE = Path(__file__).parent
PINS = "ef750d6535339b9b12ead8dd751866884927af1778b0d1f079c0673e45ffbe13"
FITS = "ea41d1ecbdb6a6b34ecb2532da243e1026b973b0dbce139b6cef2f0ad57ba413"
PHASES = ("original", "plain", "listed", "alias", "removed", "reloaded")
SIDES = ("first", "second")


def load(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def gold():
    # The first three pairs are all unordered combinations of distinct keys.
    flat = ["YN", "YU", "NU", "YY", "NN", "UU"]
    answer = {"Y": "YES", "N": "NO", "U": "UNKNOWN"}
    groups = {}
    for col in range(6):
        for side, who in enumerate(SIDES):
            groups[f"{who}-{col + 1}"] = [
                answer[flat[(col - i) % 6][side ^ ((i // 6) % 2)]] for i in range(24)
            ]
    return groups, earlier.gold()[2]


def unpack(data, host, used):
    pins, fits = load("inputs"), load("fits")
    assert digest(pins) == PINS and digest(fits) == FITS
    assert digest(load("cases")) == pins["sets"]["cases"]
    model = "small" if host == "small" else "4b"
    prior = earlier.load(host + "-new")
    meta = {
        k: v
        for k, v in prior.items()
        if k not in ("inputs", "runs", "answers", "edit", "section")
    }
    meta.update(
        format="apostate-links/1", questions=pins["sets"]["groups"], edits=fits[model]
    )
    assert prior["edit"] == fits[model]["plain"]
    assert {
        k: v for k, v in data.items() if k not in ("inputs", "runs", "answers")
    } == meta
    keys, controls = gold()
    cols = set(keys) | set(controls)
    tokens = data["inputs"]
    assert set(tokens) == cols
    for col, rows in tokens.items():
        assert len(rows) == 24 and digest(rows) == pins[model][col]
        if col in controls:
            assert rows == prior["inputs"][col]
    for j in range(1, 7):
        for x, y in zip(tokens[f"first-{j}"], tokens[f"second-{j}"], strict=True):
            assert sum(a != b for a, b in zip(x, y, strict=True)) == 1
    answers = data["answers"]
    assert len({digest(a) for a in answers}) == len(answers)
    pieces = load("pieces")
    for item in answers:
        decode(item, pieces)
        used.update(map(str, item["ids"]))
    assert set(data["runs"]) == set(PHASES)
    seen = set()
    out = {}
    for phase, batches in data["runs"].items():
        assert set(batches) == cols
        out[phase] = {}
        for col, refs in batches.items():
            assert len(refs) == 24 and all(
                type(j) is int and 0 <= j < len(answers) for j in refs
            )
            seen.update(refs)
            out[phase][col] = [answers[j] for j in refs]
    assert seen == set(range(len(answers)))
    return out


def recount(runs):
    keys, ctrl = gold()
    pairs = earlier.recount(keys, runs, "identity")
    controls = earlier.recount(ctrl, runs, "controls")
    for phase, s in pairs.items():
        s.update(change=[], same=[], missed_change=[], false_change=[], complete=[])
        s["hidden_losses"] = []
        for i in range(24):
            complete = 0
            for j in range(6):
                a, b = [f"{side}-{(j + i) % 6 + 1}" for side in SIDES]
                original = [
                    earlier.label(runs["original"][k][i]) == keys[k][i] for k in (a, b)
                ]
                if sum(original) == 1:
                    k = (a, b)[original.index(True)]
                    if earlier.label(runs[phase][k][i]) != keys[k][i]:
                        s["hidden_losses"].append(f"{k}-{i + 1}")
                tag = f"{i + 1}-{j + 1}"
                x, y = [earlier.label(runs[phase][k][i]) for k in (a, b)]
                if x == keys[a][i] and y == keys[b][i]:
                    complete += 1
                    s["change" if j < 3 else "same"].append(tag)
                elif None not in (x, y):
                    if x == y and j < 3:
                        s["missed_change"].append(tag)
                    if x != y and j >= 3:
                        s["false_change"].append(tag)
            if complete == 6:
                s["complete"].append(i + 1)
    return pairs, controls


def check(host, summary, used):
    runs = unpack(load(host), host, used)
    prior = earlier.verify_file(earlier.load(host + "-new"), host, "new", set())
    checks = {}
    for phase, ref in (
        ("removed", "original"),
        ("reloaded", "alias"),
        ("original", "original"),
        ("plain", "edited"),
    ):
        old = phase in ("original", "plain")
        target = prior[ref] if old else runs[ref]
        cols = gold()[1] if old else runs[phase]
        checks[phase] = [
            f"{col}-{i + 1}"
            for col in cols
            for i in range(24)
            if target[col][i] != runs[phase][col][i]
        ]
    assert checks == summary["checks"]
    pairs, controls = recount(runs)
    assert pairs == summary["pairs"] and controls == summary["controls"]
    outcome = pairs["alias"]
    changes = {}
    reasons = []
    for arm in PHASES[:3]:
        changes[arm] = {}
        for key in ("change", "same"):
            new, base = outcome[key], pairs[arm][key]
            gains = [x for x in new if x not in base]
            losses = [x for x in base if x not in new]
            changes[arm][key] = {"gains": gains, "losses": losses}
            if key == "change" and len(gains) <= len(losses):
                reasons.append(f"no improvement on change pairs over {arm}")
            if key == "same" and len(losses) > len(gains):
                reasons.append(f"fewer correct same-answer pairs than {arm}")
    assert changes == summary["comparison"]
    if not outcome["complete"]:
        reasons.append("no complete topic")
    for label, table in (("questions", pairs), ("controls", controls)):
        initial, edited = table["original"], table["alias"]
        if not set(initial["correct"]) <= set(edited["correct"]):
            reasons.append(f"lost correct answers on {label}")
        for key in ("invalid", "guesses"):
            if not set(edited[key]) <= set(initial[key]):
                reasons.append(f"new {key} on {label}")
    if any(checks.values()):
        reasons.append("a replay differed")
    assert reasons == summary["failures"]
    print(
        host,
        "Alias",
        len(outcome["change"]),
        "change pairs,",
        len(outcome["same"]),
        "same-answer pairs. Passed",
        not reasons,
    )
    return not reasons


def check_solo(summary):
    data = load("solo")
    cpu = load("cpu")
    meta = {k: v for k, v in cpu.items() if k not in ("inputs", "runs", "answers")}
    meta.update(
        host="local",
        questions="1cd10ed9b8208ce6ad8d35fddd0f206af91f09edf87dd7fb316aed4cf6fe3755",
        settings={**meta["settings"], "batch_size": 1},
    )
    assert {
        k: v for k, v in data.items() if k not in ("inputs", "runs", "answers")
    } == meta
    keys = gold()[0]
    assert data["inputs"] == {k: [cpu["inputs"][k][3]] for k in keys}
    table = load("pieces")
    for a in data["answers"]:
        decode(a, table)
    assert set(data["runs"]) == set(PHASES)
    changed = {}
    correct = {}
    used = set()
    for phase, cols in data["runs"].items():
        assert set(cols) == set(keys)
        changes = []
        total = 0
        for k, refs in cols.items():
            (idx,) = refs
            assert type(idx) is int and 0 <= idx < len(data["answers"])
            used.add(idx)
            row = data["answers"][idx]
            total += earlier.label(row) == keys[k][3]
            if row != cpu["answers"][cpu["runs"][phase][k][3]]:
                changes.append(k)
        changed[phase] = changes
        correct[phase] = total
    assert used == set(range(len(data["answers"])))
    assert data["runs"]["removed"] == data["runs"]["original"]
    assert data["runs"]["alias"] == data["runs"]["reloaded"]
    assert summary == {
        "topic": 4,
        "different": changed,
        "correct": correct,
        "checks": {"removed": [], "reloaded": []},
    }
    print("Verified 72 exploratory single-question replies separately.")


def verify(summary):
    used = set()
    hosts = summary["hosts"]
    assert set(hosts) == {"cpu", "gpu", "small"}
    passed = {h: check(h, v, used) for h, v in hosts.items()}
    assert used == set(load("pieces"))
    overlap = {}
    for key in ("gains", "losses"):
        a, b = [
            set(hosts[h]["comparison"]["listed"]["change"][key]) for h in ("cpu", "gpu")
        ]
        overlap[key] = sorted(a & b)
    assert overlap == summary["shared"]
    check_solo(summary["followup"])
    assert summary["passed"] is bool(
        passed["cpu"] and passed["gpu"] and overlap["gains"]
    )
    print(
        "Verified 6,048 generations, 144 pairs, 48 controls and both replays per setup."
    )


def tokenizers(paths):
    from transformers import AutoTokenizer

    import links
    import name_study
    from long_tokens import make
    from opinion_study import unpad
    from protocol import short_answers

    pins = load("inputs")
    assert digest(links.groups()) == pins["sets"]["groups"]
    for folder, hosts in zip(paths, [("cpu", "gpu"), ("small",)], strict=True):
        t = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(t, "qwen3")
        calls = name_study.plan(t, "cpu", links.groups(), {})
        tokens = {k: unpad(v) for k, v in calls.items()}
        for host in hosts:
            run = load(host)
            assert run["inputs"] == tokens
            if host == "cpu":
                assert all(
                    load("pieces")[k] == v for k, v in make(t, load("solo")).items()
                )
            assert all(load("pieces")[k] == v for k, v in make(t, run).items())
        entries = {}
        for arm in links.METHODS:
            rows = links.practice(arm)
            assert digest(rows) == pins["sets"][arm]
            for j in range(4):
                entries[f"{arm}-{j + 1}"] = rows[j * 24 : j * 24 + 24]
        practice = {
            k: unpad(v) for k, v in name_study.plan(t, "cpu", entries, {}).items()
        }
        key = "4b" if "gpu" in hosts else "small"
        assert {k: digest(v) for k, v in {**tokens, **practice}.items()} == pins[key]
        for j in range(1, 5):
            for a, b in zip(
                practice[f"alias-{j}"], practice[f"listed-{j}"], strict=True
            ):
                assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
    print(
        "Checked both tokenizers, every prompt, all three practice sets and all answer prefixes."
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
