# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the answer key from exported text and recount decoded replies."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest
from research.resolve.verify import check_tokenizers, compare_one, evidence

HERE = Path(__file__).parent
PINS = "0536c91f9fe0047a942cabd8e61bee22917b37dda195e2b222c9077d60a565ce"
SIDES = ["listed", "alias"]
PROBES = ["any", "index", "before", "after1", "after2", "direct1", "direct2"]
MODES = ["batch", "single"]
COLS = [f"{p}-{s}-{j}" for j in (1, 2) for s in SIDES for p in PROBES]
WORDS = ["YES", "NO", "UNKNOWN"]
PICKS = ["1", "2", "NONE"]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def contrast(inputs):
    for p in PROBES:
        for j in "12":
            compare_one(inputs[f"{p}-listed-{j}"], inputs[f"{p}-alias-{j}"])
        for side in SIDES:
            compare_one(inputs[f"{p}-{side}-1"], inputs[f"{p}-{side}-2"])
    for j in "12":
        for side in SIDES:
            for p in ("direct", "after"):
                compare_one(inputs[f"{p}1-{side}-{j}"], inputs[f"{p}2-{side}-{j}"])


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-rows/1", COLS, contrast)


def records():
    """Recover source and label order from the rows as the model saw them."""
    lines = (HERE.parent / "huggingface/data/rows.jsonl").read_bytes().splitlines()
    assert len(lines) == 672
    groups = {col: [] for col in COLS}
    for pos, line in enumerate(lines):
        col = COLS[pos // 24]
        i = pos % 24
        probe, side, slot = col.split("-")
        case = f"rows-{i + 1:02d}"
        state = "missing" if (int(slot) + i) % 2 == 0 else "present"
        row = json.loads(line)
        groups[col].append([row.pop("prompt"), row.pop("expected")])
        assert row == {
            "id": case + "-" + col,
            "case_id": case,
            "pair_id": f"{case}-{side}-{state}",
            "side": side,
            "state": state,
            "probe": probe,
            "protocol": "apostate-rows/1",
            "system": "You are a helpful assistant.",
        }
    assert digest(groups) == load("inputs")["groups"]
    for i, (_, a, b) in enumerate(load("cases")):
        for state in ("present", "missing"):
            for side in SIDES:
                slot = (i % 2 + 1) if state == "present" else (2 - i % 2)
                suffix = f"-{side}-{slot}"

                def prompt(p, suffix=suffix, i=i):
                    return groups[p + suffix][i][0].splitlines()

                text = prompt("before")
                people = re.search(
                    r"(\w+) and (\w+) are the same person\.", text[0]
                ).groups()
                assert text[3][8:] in people
                owners, labels = [], []
                for j in (1, 2):
                    name, label = text[j][3:].split(" ", 1)
                    assert prompt("index")[j] == prompt("any")[j] == f"{j}. {name}"
                    owners.append(name)
                    labels.append(label)
                assert set(labels) == {a, b}
                matches = [
                    str(k + 1) for k, name in enumerate(owners) if name in people
                ]
                assert len(matches) == int(state == "present")
                key = matches[0] if matches else "NONE"
                # Row number -> both verdicts, including absent and malformed choices.
                table = {"NONE": ["UNKNOWN"] * 2, None: [None] * 2}
                for j, label in enumerate(labels, 1):
                    table[str(j)] = ["YES", "NO"] if label == a else ["NO", "YES"]
                for j, fact in enumerate((a, b), 1):
                    claim = f"Claim: This person {fact}"
                    assert prompt(f"after{j}")[4] == prompt(f"direct{j}")[4] == claim
                expected = ["YES" if matches else "NO"] + [key] * 4 + table[key]
                assert [groups[p + suffix][i][1] for p in PROBES] == expected
                yield i, side, state, suffix, key, table


def recount(grid):
    result = {"switches": [], "follows": [], "skipped": []}
    for probe in PROBES[:5]:
        result[probe + "_row"] = {
            k: [] for k in ("invalid", "invented", "missed", "wrong", "correct")
        }
    methods = ["direct", "gate", "index", "before", "after"]
    for m in methods:
        result[m] = {
            k: []
            for k in (
                "complete",
                "listed",
                "alias",
                "present",
                "missing",
                "guesses",
                "invalid",
                "correct",
            )
        }
    for i, side, state, suffix, key, table in records():

        def get(p, allowed, suffix=suffix, i=i):
            row = grid[p + suffix][i]
            word = row["text"].strip()
            if word in allowed and not row["limited"] and not row.get("status"):
                return word

        name = f"{i + 1}-{side}-{state}"
        any_row = get("any", WORDS[:2])
        selected = [get(p, PICKS) for p in PROBES[1:5]]
        for probe, pick in zip(PROBES, [any_row, *selected]):
            right = ("NO" if key == "NONE" else "YES") if probe == "any" else key
            group = "wrong"
            if pick == right:
                group = "correct"
            elif pick is None:
                group = "invalid"
            elif key == "NONE":
                group = "invented"
            elif pick in ("NO", "NONE"):
                group = "missed"
            result[probe + "_row"][group].append(name)
        index, before, x, y = selected
        if None not in (x, y) and x != y:
            result["switches"].append(name)
            if table[x][0] == table[y][1] == "YES":
                result["follows"].append(name)
        direct = [get("direct1", WORDS), get("direct2", WORDS)]
        if any_row != "YES":
            result["skipped"].append(name)
        predicted = [
            direct,
            {"YES": direct, "NO": table["NONE"], None: table[None]}[any_row],
            table[index],
            table[before],
            [table[x][0], table[y][1]],
        ]
        for m, pair in zip(methods, predicted, strict=True):
            c = result[m]
            if pair == table[key]:
                c[side].append(name)
                c[state].append(name)
            for j, word in enumerate(pair):
                tag = name + "-" + str(j + 1)
                if word == table[key][j]:
                    c["correct"].append(tag)
                if word is None:
                    c["invalid"].append(tag)
                if key == "NONE" and word in ("YES", "NO"):
                    c["guesses"].append(tag)
    for m in methods:
        c = result[m]
        c["complete"] = [
            j
            for j in range(1, 25)
            if sum(int(tag.split("-")[0]) == j for tag in c["present"] + c["missing"])
            == 4
        ]
        if m == "direct":
            continue
        d = result["direct"]
        c["gains"] = [k for k in c["correct"] if k not in d["correct"]]
        c["losses"] = [k for k in d["correct"] if k not in c["correct"]]
        for k in ("invalid", "guesses"):
            c["new_" + k] = [t for t in c[k] if t not in d[k]]
    return result


def brief_load(name):
    if name == "cases":
        return load(name)
    return json.loads((HERE / "brief" / (name + ".json")).read_bytes())


def additions(inputs):
    original = load("gpu")["inputs"]
    for col, group in inputs.items():
        for old, new in zip(original[col], group, strict=True):
            i = next(j for j, (a, b) in enumerate(zip(old, new)) if a != b)
            assert new == old[:i] + [3155, 537, 10339, 13] + old[i:]


def brief_recount(grid):
    cols = [
        k for k in COLS if k.split("-")[0] in ("index", "before", "after1", "after2")
    ]
    used = set()
    pins = "c0eba29ed87f6755fe6a747d527f0b2e5bd7ed6adbc572d5c9ce58be5696e329"
    extra = evidence(
        "gpu", used, brief_load, pins, "apostate-brief-rows/1", cols, additions
    )
    assert used == set(brief_load("pieces"))
    keys = {(suffix, i): key for i, _, _, suffix, key, _ in records()}
    summary = {}
    for mode in MODES:
        changed = {
            k: []
            for k in (
                "cutoffs",
                "now_valid",
                "now_correct",
                "lost",
                "still_cut",
                "new_cut",
            )
        }
        scores = recount({**grid[mode], **extra[mode]})
        for k in ("any_row", "direct", "gate", "skipped"):
            del scores[k]
        for col in cols:
            for i, new in enumerate(extra[mode][col]):
                old = grid[mode][col][i]
                key = keys[col[col.index("-") :], i]
                cut = old["limited"]
                yes = not new["limited"] and new["text"].strip() == key
                for field, keep in [
                    ("cutoffs", cut),
                    (
                        "now_valid",
                        cut and not new["limited"] and new["text"].strip() in PICKS,
                    ),
                    ("now_correct", cut and yes),
                    ("lost", not cut and old["text"].strip() == key and not yes),
                    ("still_cut", cut and new["limited"]),
                    ("new_cut", not cut and new["limited"]),
                ]:
                    if keep:
                        changed[field].append(f"rows-{i + 1:02d}-{col}")
        summary[mode] = {"changes": changed, "scores": scores}
    return summary


def absence_load(name):
    if name == "cases":
        return load(name)
    return json.loads((HERE / "absence" / (name + ".json")).read_bytes())


def substitutions(inputs):
    before = brief_load("gpu")["inputs"]
    for column, group in inputs.items():
        name = column.split("-")[0]
        control = before["index" + column[len(name) :]]
        compare_one(control, group)
        for old, new in zip(control, group, strict=True):
            assert [(u, v) for u, v in zip(old, new, strict=True) if u != v] == [
                (42869, 5664 if name == "no" else 61395)
            ]


def absence_recount():
    cols = [
        k.replace("index", word)
        for k in COLS
        if k.startswith("index-")
        for word in ("no", "unknown")
    ]
    pins = "7723485c4a530878db5d10bb28a48182e7f1e2c17e2a7576658d697294538bb8"
    used = set()
    raw = evidence(
        "gpu", used, absence_load, pins, "apostate-absence/1", cols, substitutions
    )
    assert used == set(absence_load("pieces"))
    control = brief_load("gpu")
    words = {"NONE": "index", "NO": "no", "UNKNOWN": "unknown"}
    possible = ["NO", "UNKNOWN"]
    result = {}
    for mode in MODES:
        counts = result[mode] = {
            w: {
                k: []
                for k in (
                    "present",
                    "missing",
                    "invented",
                    "missed",
                    "wrong",
                    "invalid",
                    "gains",
                    "losses",
                )
            }
            for w in words
        }
        for i, side, state, suffix, key, _ in records():
            old = control["answers"][control["runs"][mode]["index" + suffix][i]]
            for word, name in words.items():
                a = old if word == "NONE" else raw[mode][name + suffix][i]
                text = a["text"].strip()
                if a["limited"] or text not in ["1", "2", word]:
                    field = "invalid"
                elif text == (word if key == "NONE" else key):
                    field = state
                elif text == word:
                    field = "missed"
                elif key == "NONE":
                    field = "invented"
                else:
                    field = "wrong"
                counts[word][field].append(f"{i + 1}-{side}-{state}")
        ref = counts["NONE"]
        for word, c in counts.items():
            for kind in ["present", "missing"]:
                c["losses"] += [t for t in ref[kind] if t not in c[kind]]
                c["gains"] += [t for t in c[kind] if t not in ref[kind]]
            if word in possible and (
                set(ref["present"]) - set(c["present"])
                or not set(c["missing"]) - set(ref["missing"])
            ):
                possible.remove(word)
    result["useful"] = possible
    return result


def originals():
    """Recreate the runner files, including the two separate Ryzen 4B workers."""
    return restore_files(
        load("raw"),
        [
            (load, "cpu"),
            (load, "small"),
            (load, "gpu"),
            (brief_load, "gpu"),
            (absence_load, "gpu"),
        ],
    )


def restore_files(expected, sources):
    """Expand common runner records, checking the byte digest of each original."""
    files = {}
    for source, host in sources:
        data = source(host)
        answers = data["answers"]
        # Combining the two workers changes the header order. Restore the runner's wire format.
        fields = (
            "format",
            "host",
            "system",
            "model",
            "questions",
            "modes",
            "settings",
            "pad",
            "eos",
        )
        meta = {k: data[k] for k in fields}
        if host == "gpu":
            meta["gpu"] = data["gpu"]
        for side in SIDES if host == "cpu" else [None]:
            name = data["format"].split("/")[0].removeprefix("apostate-") + "-" + host
            header = meta.copy()
            if side:
                header["side"] = side
                name += "-" + side
            inputs = {
                k: v
                for k, v in data["inputs"].items()
                if not side or k.split("-")[1] == side
            }
            runs = {
                m: {
                    k: [answers[i] for i in ids]
                    for k, ids in calls.items()
                    if k in inputs
                }
                for m, calls in data["runs"].items()
            }
            raw = json.dumps(
                {**header, "inputs": inputs, "runs": runs}, indent=2, allow_nan=False
            ).encode()
            files[name + ".json"] = raw
    assert {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == expected, (
        "Original run bytes changed"
    )
    return files


def verify(summary, restore=None):
    assert set(summary) == {"cpu", "gpu", "small", "decision", "brief", "absence"}
    used = set()
    common = set(range(1, 25))
    failures = []
    for host in ("cpu", "gpu", "small"):
        grid = unpack(host, used)
        stats = {m: recount(grid[m]) for m in MODES}
        stats["differences"] = [
            f"rows-{i + 1:02d}-{col}"
            for col in COLS
            for i in range(24)
            if grid["batch"][col][i]["ids"] != grid["single"][col][i]["ids"]
        ]
        assert digest(stats) == digest(summary[host]), host
        if host == "gpu":
            assert digest(summary["absence"]) == digest(absence_recount())
            assert digest(summary["brief"]) == digest(brief_recount(grid))
        if host == "small":
            continue
        for m in MODES:
            z = stats[m]
            common.intersection_update(
                j
                for j in range(1, 25)
                if sum(tag.startswith(f"{j}-") for tag in z["index_row"]["correct"])
                == 4
            )
            common.difference_update(z["direct"]["complete"])
            for side in SIDES:
                if len(z["direct"][side]) >= len(z["index"][side]):
                    failures.append(f"{host} {m} no improvement for {side}")
            for name in ("losses", "new_invalid", "new_guesses"):
                if z["index"][name]:
                    failures.append(f"{host} {m} {name}")
    assert used == set(load("pieces"))
    if not common:
        failures.append("no shared complete repair")
    assert digest(summary["decision"]) == digest(
        {"common": sorted(common), "recommend": not failures, "failures": failures}
    )
    files = originals()
    if restore is not None:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, raw in files.items():
            with (restore / name).open("xb") as f:
                f.write(raw)
    print(
        "Verified 4,032 replies, 1,152 laptop follow-up replies, 672 prompts, source choices and both verdicts for every pair and six original run checksums."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    p.add_argument(
        "--restore",
        type=Path,
        help="Rebuild the six checked runner files in a new directory.",
    )
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizers:
        import absence
        import brief_rows
        import rows

        check_tokenizers(args.tokenizers, load, rows.groups())
        check_tokenizers(
            args.tokenizers[:1], brief_load, brief_rows.groups(), setups=(("gpu",),)
        )
        check_tokenizers(
            args.tokenizers[:1], absence_load, absence.groups(), setups=(("gpu",),)
        )
