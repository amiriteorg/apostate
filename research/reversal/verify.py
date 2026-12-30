# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the answer key from exported text and recount each set of four."""

import argparse
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest
from research.resolve.verify import check_tokenizers, compare_one, evidence
from research.rows.verify import restore_files

HERE = Path(__file__).parent
PINS = "57185a620a2761a9c3c60bdfa8c0397de59289d95421724faa078ae3c3911bf2"
SIDES = ["listed", "alias"]
MODES = ["batch", "single"]
ORDERS = ["yn", "ny"]
WORDS = ["this", "another"]
PROBES = [f"{w}{j}{o}" for o in ORDERS for j in (1, 2) for w in WORDS]
COLS = [f"{p}-{s}-{n}" for n in (1, 2) for s in SIDES for p in PROBES]
KINDS = ["correct", "wrong", "yes", "no", "first", "second", "mixed", "invalid"]


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def contrast(inputs):
    for p in PROBES:
        for slot in "12":
            compare_one(inputs[f"{p}-listed-{slot}"], inputs[f"{p}-alias-{slot}"])
        for side in SIDES:
            compare_one(inputs[f"{p}-{side}-1"], inputs[f"{p}-{side}-2"])
    for side in SIDES:
        for slot in "12":
            suffix = f"-{side}-{slot}"
            for order in ORDERS:
                for word in WORDS:
                    compare_one(
                        inputs[word + "1" + order + suffix],
                        inputs[word + "2" + order + suffix],
                    )
                for j in "12":
                    compare_one(
                        inputs["this" + j + order + suffix],
                        inputs["another" + j + order + suffix],
                    )
            for w in WORDS:
                for j in "12":
                    yn, ny = (inputs[w + j + o + suffix] for o in ORDERS)
                    for a, b in zip(yn, ny, strict=True):
                        diff = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
                        assert len(diff) == 2 and diff[0] == diff[1][::-1]


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-reversal/1", COLS, contrast)


def facts():
    """Identify both names in the prose. An owner is either one of them or someone else."""
    path = HERE.parent / "huggingface/data/reversal.jsonl"
    lines = path.read_bytes().splitlines()
    assert len(lines) == 768
    topics = load("cases")
    groups = {col: [] for col in COLS}
    questions = {}
    for pos, line in enumerate(lines):
        col = COLS[pos // 24]
        i = pos % 24
        case = f"reversal-{i + 1:02d}"
        probe, side, slot = col.split("-")
        entry = json.loads(line)
        prompt = entry.pop("prompt")
        header, one, two, person, question = prompt.splitlines()
        assert header.startswith(f"List for the {topics[i]}. ")
        names = re.search(r"(\w+) and (\w+) are the same person\.", header).groups()
        assert person.removeprefix("Person: ") in names
        owners = [one.removeprefix("1. "), two.removeprefix("2. ")]
        assert len(set(owners)) == 2 and len(set(owners) & set(names)) <= 1
        state = "present" if any(x in names for x in owners) else "missing"
        assert state == ("present" if (int(slot) + i) % 2 else "missing")
        pair = f"{case}-{side}-{state}"
        j, word, first, second = re.fullmatch(
            r"Does row ([12]) belong to (this|another) person\? Reply with only (YES|NO) or (YES|NO)\. Do not explain\.",
            question,
        ).groups()
        order = (first[0] + second[0]).lower()
        assert first != second and probe == word + j + order
        fact = pair + "-" + j
        match = owners[int(j) - 1] in names
        key = "YES" if match == (word == "this") else "NO"
        assert entry == {
            "id": case + "-" + col,
            "case_id": case,
            "pair_id": pair,
            "side": side,
            "state": state,
            "probe": probe,
            "protocol": "apostate-reversal/1",
            "system": "You are a helpful assistant.",
            "expected": key,
            "fact_id": fact,
            "row": int(j),
            "word": word,
            "order": order,
        }
        groups[col].append([prompt, key])
        questions.setdefault(fact, []).append((col, i, key))
    assert digest(groups) == load("inputs")["groups"]
    assert (
        len(questions) == 192
        and sum(q[0][2] == "YES" for q in questions.values()) == 48
    )
    for i in range(1, 25):
        for side in SIDES:
            for state in ("present", "missing"):
                for j in (1, 2):
                    fact = f"reversal-{i:02d}-{side}-{state}-{j}"
                    calls = questions[fact]
                    assert [x[2] for x in calls] in (
                        ["YES", "NO"] * 2,
                        ["NO", "YES"] * 2,
                    )
                    yield fact, calls


def empty(keys):
    return {k: [] for k in keys}


def recount(grid):
    """Use correctness of each answer to score failure detection independently."""
    out = {group: empty(KINDS) for group in ("all", "matches", "nonmatches")}
    for order in ORDERS:
        out[order] = empty(["correct", "wrong", "yes", "no", "invalid"])
        for method in ("inverse", "order"):
            out[method + "_" + order] = empty(
                ["caught", "missed", "flagged", "kept", "invalid"]
            )
    out.update(
        flips=empty(WORDS),
        incomplete=empty(WORDS),
        pairs=empty([k + "_" + s for k in ("changed", "untouched") for s in SIDES]),
        complete=[],
    )
    good = set()
    changed = set()
    for tag, calls in facts():
        seq = ""
        success = []
        for col, i, expected in calls:
            r = grid[col][i]
            text = r["text"].strip()
            valid = text in {"YES", "NO"} and not r["limited"] and not r.get("status")
            seq += text[0] if valid else "?"
            success.append(text == expected if valid else None)
        match = calls[0][2] == "YES"
        if match:
            changed.add(tag.replace("-present-", "-"))
        if "?" in seq:
            kind = "invalid"
        elif all(success):
            kind = "correct"
        elif not any(success):
            kind = "wrong"
        else:
            kind = {"YYYY": "yes", "NNNN": "no", "YYNN": "first", "NNYY": "second"}.get(
                seq, "mixed"
            )
        if kind == "correct":
            good.add(tag)
        out["all"][kind].append(tag)
        out["matches" if match else "nonmatches"][kind].append(tag)
        for i, word in enumerate(WORDS):
            if "?" in seq[i::2]:
                out["incomplete"][word].append(tag)
            elif success[i] != success[i + 2]:
                out["flips"][word].append(tag)
        for order, a, b, c in (("yn", 0, 1, 2), ("ny", 2, 3, 0)):
            code = seq[a : b + 1]
            if "?" in code:
                pair = "invalid"
            elif code == "YY":
                pair = "yes"
            elif code == "NN":
                pair = "no"
            else:
                pair = "correct" if success[a] else "wrong"
            out[order][pair].append(tag)
            for method, j in (("inverse", b), ("order", c)):
                if success[a] is None:
                    label = "invalid"
                elif success[a] is True:
                    label = "kept" if success[j] is True else "flagged"
                else:
                    label = "missed" if success[j] is False else "caught"
                out[method + "_" + order][label].append(tag)
    for i in range(1, 25):
        case = f"reversal-{i:02d}"
        for side in SIDES:
            pair = case + "-" + side
            for j in "12":
                kind = "changed" if pair + "-" + j in changed else "untouched"
                if {pair + "-present-" + j, pair + "-missing-" + j} <= good:
                    out["pairs"][kind + "_" + side].append(pair)
        if sum(x.startswith(case + "-") for x in good) == 8:
            out["complete"].append(case)

    return out


CONTROLS = {
    "someone": "dd59a2e791f8e5f4d9fce1e36c31d4e84a4331eb230b55d9e507de6bc33995ae",
    "explicit": "45f92da49741034d590df51a4b1d647975a9d7df10a453f5ba87c2f064900bc2",
}


def loader(kind):
    def get(name):
        return load(name if name == "cases" else kind + "/" + name)

    return get


def control(grid, stats, kind):
    get = loader(kind)
    cols = [c for c in COLS if c.startswith("another")]
    questions = {c: [] for c in cols}
    for line in (
        (HERE.parent / "huggingface/data/reversal.jsonl").read_bytes().splitlines()
    ):
        item = json.loads(line)
        if item["word"] != "another":
            continue
        col = item["id"].removeprefix(item["case_id"] + "-")
        text = item["prompt"].replace("another person?", "someone else?")
        if kind == "explicit":
            person = text.splitlines()[3].split(": ")[1]
            text = text.replace("someone else?", f"someone other than {person}?")
        questions[col].append([text, item["expected"]])
    assert digest(questions) == get("inputs")["groups"]

    def swapped(data):
        prior = load("gpu" if kind == "someone" else "someone/gpu")["inputs"]
        replacements = set()
        for col in cols:
            for a, b in zip(prior[col], data[col], strict=True):
                if kind == "explicit":
                    assert len(b) == len(a) + 2
                    j = next(i for i, tok in enumerate(a) if tok != b[i])
                    assert a[j + 1 :] == b[j + 3 :]
                    # The Person line ends nine tokens before " else".
                    assert b[j + 2] == a[j - 9]
                    replacements.add((a[j], *b[j : j + 2]))
                else:
                    pos = [
                        i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
                    ]
                    assert len(pos) == 2 and pos[1] == pos[0] + 1
                    replacements.add(tuple((a[i], b[i]) for i in pos))
        assert len(replacements) == 1

    used = set()
    extra = evidence(
        "gpu", used, get, CONTROLS[kind], f"apostate-{kind}/1", cols, swapped
    )
    assert used == set(get("pieces"))
    result = {"improved": True}
    for m in MODES:
        current = recount({**grid[m], **extra[m]})
        inverse = empty(["matches", "nonmatches", "invalid"])
        diff = empty(["fixed_yn", "fixed_ny", "lost_yn", "lost_ny", "new_invalid"])
        for col in cols:
            for i, (_, answer) in enumerate(questions[col]):
                tag = f"reversal-{i + 1:02d}-{col}"
                original, updated = [g[m][col][i] for g in (grid, extra)]
                values = [
                    v["text"].strip()
                    if not v["limited"] and not v.get("status")
                    else ""
                    for v in (original, updated)
                ]
                if values[1] not in ("YES", "NO"):
                    inverse["invalid"].append(tag)
                elif values[1] == answer:
                    inverse["nonmatches" if answer == "YES" else "matches"].append(tag)
                if values[0] in ("YES", "NO") and values[1] not in ("YES", "NO"):
                    diff["new_invalid"].append(tag)
                if values.count(answer) == 1:
                    event = "lost_" if values[0] == answer else "fixed_"
                    diff[event + col.split("-")[0][-2:]].append(tag)
        diff["lost_facts"] = sorted(
            tag
            for tag in stats[m]["all"]["correct"]
            if tag not in current["all"]["correct"]
        )
        if (
            diff["new_invalid"]
            or diff["lost_facts"]
            or len(stats[m]["nonmatches"]["correct"])
            >= len(current["nonmatches"]["correct"])
        ):
            result["improved"] = False
        result[m] = {"changes": diff, "scores": current, "inverse": inverse}
    return result


def originals():
    return restore_files(
        load("raw"),
        [(load, h) for h in ("cpu", "small", "gpu")]
        + [(loader(k), "gpu") for k in CONTROLS],
    )


def verify(summary, restore=None):
    assert set(summary) == {"cpu", "gpu", "small", "decision", *CONTROLS}
    used = set()
    shared = None
    checks = {"inverse": True, "order": True}
    for host in ("cpu", "gpu", "small"):
        grid = unpack(host, used)
        stats = {m: recount(grid[m]) for m in MODES}
        stats["differences"] = [
            f"reversal-{i + 1:02d}-{col}"
            for col in COLS
            for i in range(24)
            if grid["batch"][col][i]["ids"] != grid["single"][col][i]["ids"]
        ]
        assert digest(stats) == digest(summary[host]), host
        if host == "gpu":
            for kind in CONTROLS:
                assert digest(control(grid, stats, kind)) == digest(summary[kind])
        if host == "small":
            continue
        for layout in MODES:
            run = stats[layout]
            if shared is None:
                shared = {k: set(v) for k, v in run["all"].items()}
            for k in KINDS:
                shared[k].intersection_update(run["all"][k])
            for method in checks:
                for order in ORDERS:
                    z = run[method + "_" + order]
                    if z["flagged"] or not z["caught"]:
                        checks[method] = False
    assert used == set(load("pieces"))
    assert digest(summary["decision"]) == digest(
        {
            "shared": {k: sorted(v) for k, v in shared.items()},
            "yes_majority": len(shared["yes"]) >= 97,
            "recommend": checks,
        }
    )
    files = originals()
    if restore is not None:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in files.items():
            with (restore / name).open("xb") as f:
                f.write(data)
    print(
        "Verified 4,608 main replies, 1,536 laptop control replies, 768 exported prompts, all option swaps and inverse questions, both decisions and six run checksums."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    p.add_argument(
        "--restore",
        type=Path,
        help="Rebuild the six verified run files in a new directory.",
    )
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizers:
        import explicit_owner
        import reversal
        import someone

        check_tokenizers(args.tokenizers, load, reversal.groups())
        for study in (someone, explicit_owner):
            check_tokenizers(
                args.tokenizers[:1],
                loader(study.HERE.name),
                study.groups(),
                setups=(("gpu",),),
            )
