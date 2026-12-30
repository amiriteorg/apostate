# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the answer key from exported text and recount decoded replies."""

import argparse
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest
from research.resolve.verify import check_tokenizers, compare_one, evidence

HERE = Path(__file__).parent
PINS = "e8f4a8263986326936cf1e4b93b8fe880688ab73d14c2a7eb383c6a30d363d83"
SIDES = ["listed", "alias"]
PROBES = ["check1", "check2", "index", "direct1", "direct2"]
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
            for p in ("direct", "check"):
                compare_one(inputs[f"{p}1-{side}-{j}"], inputs[f"{p}2-{side}-{j}"])


def unpack(host, used):
    return evidence(host, used, load, PINS, "apostate-owners/1", COLS, contrast)


def exported():
    lines = (HERE.parent / "huggingface/data/owners.jsonl").read_bytes().splitlines()
    assert len(lines) == 480
    groups = {col: [] for col in COLS}
    for pos, line in enumerate(lines):
        col = COLS[pos // 24]
        i = pos % 24
        probe, side, slot = col.split("-")
        case = f"owners-{i + 1:02d}"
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
            "protocol": "apostate-owners/1",
            "system": "You are a helpful assistant.",
        }
    assert digest(groups) == load("inputs")["groups"]
    return groups


def records():
    """Recover source and label order from the rows as the model saw them."""
    groups = exported()
    for i, (_, a, b) in enumerate(load("cases")):
        for side in SIDES:
            for state in ("present", "missing"):
                slot = (i % 2 + 1) if state == "present" else (2 - i % 2)
                suffix = f"-{side}-{slot}"

                def prompt(p, suffix=suffix, i=i):
                    return groups[p + suffix][i][0].splitlines()

                text = prompt("direct1")
                assert text[:4] == prompt("direct2")[:4]
                assert text[0] == "Record: " + prompt("index")[0]
                for probe in ("check1", "check2"):
                    assert prompt(probe)[:4] == prompt("index")[:4]
                    assert prompt(probe)[4].startswith(f"Does row {probe[-1]} belong ")
                assert text[3] == prompt("index")[3]
                people = re.search(
                    r"(\w+) and (\w+) are the same person\.", text[0]
                ).groups()
                assert text[3][8:] in people
                owners, labels = [], []
                for j in (1, 2):
                    name, label = text[j][3:].split(" ", 1)
                    assert prompt("index")[j] == f"{j}. {name}"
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
                    assert prompt(f"direct{j}")[4] == claim
                expected = (
                    ["YES" if n == key else "NO" for n in "12"] + [key] + table[key]
                )
                assert [groups[p + suffix][i][1] for p in PROBES] == expected
                yield i, side, state, suffix, key, table


def collect(*names):
    return {name: [] for name in names}


def recount(grid):
    """Derive each decision from the printed reply and the exported roster."""
    lookup = ("index", "separate")
    totals = {
        "checks": collect(
            "hits",
            "missed",
            "false",
            "rejections",
            "invalid",
            "untouched",
            "validity_changed",
            "target_changed",
        )
    }
    for label in lookup:
        totals[label + "_row"] = collect(
            "present",
            "missing",
            "invented",
            "missed",
            "wrong",
            "invalid",
            "conflict",
            "listed",
            "alias",
        )
    for label in ("direct", *lookup):
        totals[label] = collect("correct", "invalid", "conflict", "guesses", "complete")
    by_name = {}
    for i, side, state, suffix, key, table in records():

        def read_word(p, options, suffix=suffix, i=i):
            row = grid[p + suffix][i]
            text = row["text"].strip()
            if not row.get("status") and not row["limited"] and text in options:
                return text

        pair = f"{i + 1}-{side}"
        tag = pair + "-" + state
        votes = [read_word(p, WORDS[:2]) for p in PROBES[:2]]
        for number, word in enumerate(votes, 1):
            if word is None:
                bucket = "invalid"
            elif key == str(number):
                bucket = {"YES": "hits", "NO": "missed"}[word]
            else:
                bucket = {"YES": "false", "NO": "rejections"}[word]
            totals["checks"][bucket].append(f"{tag}-{number}")
        if state == "present":
            by_name[pair] = (votes, key)
        else:
            before, real = by_name[pair]
            yes = int(real) - 1
            if (before[yes], votes[yes]) == ("YES", "NO"):
                totals["checks"]["target_changed"].append(pair)
            opposite = before[1 - yes], votes[1 - yes]
            if opposite[0] != opposite[1]:
                totals["checks"][
                    "validity_changed" if None in opposite else "untouched"
                ].append(pair)
        # One match selects its index. Two matches cannot identify a unique source.
        result = None
        if None not in votes:
            if votes.count("YES") == 1:
                result = str(votes.index("YES") + 1)
            else:
                result = "CONFLICT" if votes.count("YES") == 2 else "NONE"
        choices = {"index": read_word("index", PICKS), "separate": result}
        answers = {"direct": [read_word(p, WORDS) for p in PROBES[-2:]]}
        for name, pick in choices.items():
            source = totals[name + "_row"]
            if pick == key:
                bucket = state
            elif pick is None:
                bucket = "invalid"
            elif pick == "CONFLICT":
                bucket = "conflict"
            elif pick == "NONE":
                bucket = "missed"
            else:
                bucket = "wrong" if state == "present" else "invented"
            source[bucket].append(tag)
            if bucket == "missing" and pair + "-present" in source["present"]:
                source[side].append(pair)
            answers[name] = table.get(pick, [None, None])
        for name, words in answers.items():
            for j, (word, expected) in enumerate(
                zip(words, table[key], strict=True), 1
            ):
                cid = f"{tag}-{j}"
                if word is None:
                    totals[name][
                        "conflict" if choices.get(name) == "CONFLICT" else "invalid"
                    ].append(cid)
                elif word == expected:
                    totals[name]["correct"].append(cid)
                elif state == "missing":
                    totals[name]["guesses"].append(cid)
    for name in answers:
        correct = totals[name]["correct"]
        totals[name]["complete"] = [
            i
            for i in range(1, 25)
            if sum(c.split("-")[0] == str(i) for c in correct) == 8
        ]
    for name in ("direct", "index"):
        result = collect("gains", "losses", "new_guesses", "new_failed")
        first, second = totals[name], totals["separate"]
        for key in ("correct", "guesses", "invalid", "conflict"):
            for tag in second[key]:
                if key == "correct" and tag not in first[key]:
                    result["gains"].append(tag)
                if key == "guesses" and tag not in first[key]:
                    result["new_guesses"].append(tag)
                if (
                    key in ("invalid", "conflict")
                    and tag not in first["invalid"] + first["conflict"]
                ):
                    result["new_failed"].append(tag)
        result["losses"] = [
            cid for cid in first["correct"] if cid not in second["correct"]
        ]
        totals["vs_" + name] = result
    initial, combined = totals["index_row"], totals["separate_row"]
    totals["lost_real"] = [
        t for t in initial["present"] if t not in combined["present"]
    ]
    totals["new_failures"] = [
        t
        for t in combined["invalid"] + combined["conflict"]
        if t not in initial["invalid"]
    ]
    return totals


def visible_load(name):
    return load(name if name == "cases" else "visible/" + name)


def changes(grid, cols):
    return [
        f"owners-{i + 1:02d}-{col}"
        for col in cols
        for i in range(24)
        if grid["batch"][col][i]["ids"] != grid["single"][col][i]["ids"]
    ]


def control(original, stats):
    cols = [col for col in COLS if col.startswith("check")]
    # Rebuild the shorter questions directly from the released JSON Lines.
    groups = exported()
    shorter = {}
    for col in cols:
        keep = int(col[5])
        shorter[col] = []
        for text, answer in groups[col]:
            lines = text.splitlines()
            shorter[col].append(
                ["\n".join([lines[0], lines[keep], *lines[3:]]), answer]
            )
    assert digest(shorter) == visible_load("inputs")["groups"]
    prior = load("gpu")["inputs"]

    def deletion(inputs):
        for col in cols:
            for a, b in zip(prior[col], inputs[col], strict=True):
                assert any(a[:j] + a[j + 4 :] == b for j in range(len(b) + 1))
        assert len({tuple(seq) for col in cols for seq in inputs[col]}) == 144

    used = set()
    extra = evidence(
        "gpu",
        used,
        visible_load,
        "e7aee4b9fd3b4460a1ef0fc237ce86b471efab6e4bfcfde8530662a663fcce82",
        "apostate-visible/1",
        cols,
        deletion,
    )
    assert used == set(visible_load("pieces"))
    ids = visible_load("gpu")["inputs"]
    result = {"differences": changes(extra, cols), "improved": True}
    for layout in MODES:
        changed = []
        for k in cols[:4]:
            other = k[:-1] + "2"
            for i, (a, b) in enumerate(zip(ids[k], ids[other], strict=True)):
                if (
                    a == b
                    and extra[layout][k][i]["ids"] != extra[layout][other][i]["ids"]
                ):
                    changed.append(f"owners-{i + 1:02d}-{k}")
        new = recount({**original[layout], **extra[layout]})
        old = stats[layout]
        hits = [
            tag for tag in old["checks"]["hits"] if tag not in new["checks"]["hits"]
        ]
        invalid = [
            tag
            for tag in new["checks"]["invalid"]
            if tag not in old["checks"]["invalid"]
        ]
        if (
            hits
            or invalid
            or len(old["checks"]["false"]) <= len(new["checks"]["false"])
        ):
            result["improved"] = False
        before = old["separate"]["correct"]
        after = new["separate"]["correct"]
        result[layout] = {
            **{k: new[k] for k in ("checks", "separate", "separate_row")},
            "lost_hits": hits,
            "new_invalid": invalid,
            "gains": [tag for tag in after if tag not in before],
            "losses": [tag for tag in before if tag not in after],
            "changed_repeats": changed,
        }
    return result


def originals():
    from research.rows.verify import restore_files

    return restore_files(
        load("raw"),
        [(load, "cpu"), (load, "small"), (load, "gpu"), (visible_load, "gpu")],
    )


def verify(summary, restore=None):
    assert set(summary) == {"cpu", "gpu", "small", "decision", "visible"}
    used = set()
    common = set(range(1, 25))
    sources = []
    verdicts = []
    for host in ("cpu", "gpu", "small"):
        grid = unpack(host, used)
        stats = {m: recount(grid[m]) for m in MODES}
        stats["differences"] = changes(grid, COLS)
        assert digest(stats) == digest(summary[host]), host
        if host == "gpu":
            assert digest(control(grid, stats)) == digest(summary["visible"])
        if host == "small":
            continue
        for layout in MODES:
            z = stats[layout]
            prefix = f"{host} {layout} "
            for side in SIDES:
                if len(z["index_row"][side]) >= len(z["separate_row"][side]):
                    sources.append(prefix + "no gain for " + side)
            for k in ("lost_real", "new_failures"):
                if z[k]:
                    sources.append(prefix + k)
            if len(z["vs_direct"]["gains"]) <= len(z["vs_direct"]["losses"]):
                verdicts.append(prefix + "no gain over direct")
            for k in ("losses", "new_guesses", "new_failed"):
                if z["vs_direct"][k]:
                    verdicts.append(prefix + k)
            common &= set(z["separate"]["complete"]) - set(z["direct"]["complete"])
    assert used == set(load("pieces"))
    if not common:
        verdicts.append("no shared complete repair")
    assert digest(summary["decision"]) == digest(
        {
            "common": sorted(common),
            "better_source": not sources,
            "recommend": not sources and not verdicts,
            "source_failures": sources,
            "verdict_failures": verdicts,
        }
    )
    files = originals()
    if restore is not None:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in files.items():
            with (restore / name).open("xb") as f:
                f.write(data)
    print(
        "Verified 2,880 replies, 384 laptop control replies, 480 exported prompts, both decisions and five original run checksums."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    p.add_argument(
        "--restore",
        type=Path,
        help="Rebuild the five verified run files in a new directory.",
    )
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizers:
        import owners
        import visible

        check_tokenizers(args.tokenizers, load, owners.groups())
        check_tokenizers(
            args.tokenizers[:1], visible_load, visible.groups(), setups=(("gpu",),)
        )
