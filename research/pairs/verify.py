# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild keys from the two printed lines, then independently score the saved replies."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import verify_runs
from research.order.verify import SYSTEM, bytes_of, dataset, digest

HERE = Path(__file__).parent
PINS = "f1105d48c5e2259630a4a361c57ebe0f06518110454ae76177d118039d853f26"
FILES = {"cpu": "q4", "gpu": "gpu", "smol": "smol"}
WORDS = ("person", "line")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def keys():
    names = load("cases")
    pins = load("inputs")
    assert digest(pins) == PINS and digest(names) == pins["cases"]
    groups = name_questions("pairs", names)
    assert digest(groups) == pins["questions"]
    return groups


def name_questions(stem, names):
    rows = dataset(stem)
    assert len({n.casefold() for row in names for n in row}) == 96
    assert len(rows) == len({r["prompt"] for r in rows}) == 1536
    groups = {}
    questions = {}
    for n, r in enumerate(rows):
        i = n % 24
        case = f"{stem}-{i + 1:02d}"
        assert r["protocol"] == f"apostate-{stem}/1" and r["system"] == SYSTEM
        assert r["case_id"] == case
        word, q, a, b, o = r["id"].removeprefix(case + "-").split("-")
        col = f"{word}-{q}-{a}-{b}-{o}"
        assert r["id"] == case + "-" + col and r["question_id"] == case + "-" + q
        assert r["pairing"] == int(a) and r["reversed"] is bool(int(b))
        assert r["order"] == o and r["wording"] == word
        text = r["prompt"]
        _, first, second, question = text.splitlines()
        x, y, kind, order = re.fullmatch(
            r"Are (\w+) and (\w+) listed ((?:for|on) the same (?:person|line))\? Reply with only (yes or no|no or yes)\. Do not explain\.",
            question,
        ).groups()
        assert (
            kind == {"person": "for the same person", "line": "on the same line"}[word]
        )
        assert order == {"yn": "yes or no", "ny": "no or yes"}[o]
        assert questions.setdefault(r["question_id"], (x, y)) == (x, y)
        lines = [set(line[3:].split(" and ")) for line in (first, second)]
        assert (
            lines[0] | lines[1] == set(names[i]) and {x, y} <= set(names[i]) and x != y
        )
        key = "yes" if {x, y} in lines else "no"
        assert r["expected"] == key
        groups.setdefault(col, []).append((text, key))
    assert len(questions) == 96
    for k, v in groups.items():
        w, q, a, b, o = k.split("-")
        assert len(v) == 24 and sum(y == "yes" for _, y in v) == 12
        for i, (_, key) in enumerate(v):
            assert groups[f"{w}-{q}-{1 - int(a)}-{b}-{o}"][i][1] != key
            assert groups[f"{w}-{q}-{a}-{1 - int(b)}-{o}"][i][1] == key
    return groups


def check_tokens(key, groups):
    ids = load(key + "-inputs")
    pins = load("inputs")
    assert list(ids) == list(groups) and digest(ids) == pins[key]["tokens"]
    assert {k: digest(v) for k, v in ids.items()} == pins[
        "small" if key == "smol" else "4b"
    ]
    assert {len(t) for v in ids.values() for t in v} == {69 if key == "q4" else 72}
    check_changes(ids)
    return ids


def check_changes(ids):
    for k, v in ids.items():
        w, q, a, b, o = k.split("-")
        for other in (
            f"{w}-{q}-{1 - int(a)}-{b}-{o}",
            f"{w}-{q}-{a}-{1 - int(b)}-{o}",
            f"{w}-{q}-{a}-{b}-{o[::-1]}",
            f"{WORDS[1 - WORDS.index(w)]}-{q}-{a}-{b}-{o}",
        ):
            for x, y in zip(v, ids[other], strict=True):
                assert sum(j != k for j, k in zip(x, y, strict=True)) == 2


def raw(host, groups):
    return verify_runs.raw(host, groups, load, "apostate-pairs/1")


def recount(groups, grid, word, folded, stem="pairs"):
    good = []
    invalid = []
    replies = {}
    complete = []
    all_right = []
    yes = 0
    for i in range(24):
        prefix = f"{stem}-{i + 1:02d}"
        before = len(good)
        for q in range(4):
            qid = f"{prefix}-{q}"
            start = len(good)
            for col in groups:
                if not col.startswith(f"{word}-{q}-"):
                    continue
                tag = prefix + "-" + col.split("-", 1)[1]
                row = grid[col][i]
                v = row["text"].strip()
                if folded and v.isascii():
                    v = v.lower()
                if row["limited"] or v not in ("yes", "no"):
                    invalid.append(tag)
                elif v == groups[col][i][1]:
                    good.append(tag)
                    yes += int(v == "yes")
                replies[tag] = v
            if len(good) == start + 8:
                complete.append(qid)
        if len(good) == before + 32:
            all_right.append(prefix)
    result = {
        "correct": good,
        "complete": complete,
        "groups": all_right,
        "invalid": invalid,
        "yes": yes,
        "no": len(good) - yes,
    }
    right = set(good)
    bad = set(invalid)
    for kind, j in (("swap", -3), ("reverse", -2), ("order", -1)):
        categories = (
            ("both", "reversed", "yes", "no", "invalid")
            if j == -3
            else ("both", "wrong", "lost", "gained", "invalid")
        )
        stats = {k: [] for k in categories}
        for tag, v in replies.items():
            pos = tag.split("-")
            if pos[j] not in ("0", "yn"):
                continue
            pos[j] = "ny" if j == -1 else "1"
            other = "-".join(pos)
            if tag in bad or other in bad:
                k = "invalid"
            elif tag in right and other in right:
                k = "both"
            elif tag in right:
                k = v if j == -3 else "lost"
            elif other in right:
                k = v if j == -3 else "gained"
            else:
                k = "reversed" if j == -3 else "wrong"
            stats[k].append(tag)
        assert sum(map(len, stats.values())) == 384
        result[kind] = stats
    return result


def compare(groups, grid, folded):
    a, b = (recount(groups, grid, w, folded) for w in WORDS)
    delta = {}
    for k, gain, loss in (
        ("correct", "fixed", "broken"),
        ("complete", "gained", "lost"),
        ("groups", "groups_gained", "groups_lost"),
    ):
        delta[gain] = sorted(set(b[k]) - set(a[k]))
        delta[loss] = sorted(set(a[k]) - set(b[k]))
    delta["new_invalid"] = sorted(set(b["invalid"]) - set(a["invalid"]))
    passed = (
        set(a["complete"]) < set(b["complete"])
        and len(a["correct"]) < len(b["correct"])
        and set(b["invalid"]) <= set(a["invalid"])
    )
    return {"person": a, "line": b, "changes": delta, "passed": passed}


def measure(groups, data):
    grid = data["runs"]["batch"]
    controls = {
        method: {w: {"correct": right, "complete": whole} for w in WORDS}
        for method, right, whole in (("parser", 768, 96), ("frozen", 384, 0))
    }
    return {
        "exact": compare(groups, grid, False),
        "folded": compare(groups, grid, True),
        "controls": controls,
    }


def replay(groups, cpu):
    """The separately collected pairs-01-1 follow-up uses one prompt per call."""
    extra = load("replay")
    assert (
        hashlib.sha256(bytes_of(extra)).hexdigest()
        == "4e79e29a35a6262d1d6eee441246d16e78f72f88b099ae689a0a0fbb2d215848"
    )
    cols = {k: [rows[0]] for k, rows in groups.items() if k.split("-")[1] == "1"}
    assert len(cols) == 16 and digest(cols) == extra["questions"]
    for k in ("format", "system", "model", "modes", "eos"):
        assert extra[k] == cpu[k]
    assert all(extra["settings"][k] == v for k, v in cpu["settings"].items())
    tokens = load("q4-inputs")
    assert extra["inputs"] == {k: [tokens[k][0]] for k in cols}
    assert extra["runs"] == {"batch": {k: [cpu["runs"]["batch"][k][0]] for k in cols}}


def verify(summary, restore=None):
    groups = keys()
    for key in ("q4", "smol"):
        check_tokens(key, groups)
    hashes = load("raw")
    assert set(hashes) == {f"{v}.json" for v in FILES.values()}
    data = {h: raw(h, groups) for h in FILES}
    results = {}
    for h, v in data.items():
        assert hashlib.sha256(bytes_of(v)).hexdigest() == hashes[FILES[h] + ".json"]
        results[h] = measure(groups, v)
        assert results[h] == summary[h], h
    a, b = (results[h]["exact"] for h in ("cpu", "gpu"))
    shared = [k for k in a["changes"]["gained"] if k in b["changes"]["gained"]]
    ok = bool(shared) and a["passed"] and b["passed"]
    results["decision"] = {
        "shared": shared,
        "qwen": ok,
        "both": ok and results["smol"]["exact"]["passed"],
    }
    cpu, gpu = (data[h]["runs"]["batch"] for h in ("cpu", "gpu"))
    results["hardware"] = sorted(
        f"pairs-{i + 1:02d}-{k}"
        for i in range(24)
        for k in groups
        if cpu[k][i] != gpu[k][i]
    )
    assert results == summary
    replay(groups, data["cpu"])
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        with (restore / "replay.json").open("xb") as f:
            f.write(bytes_of(load("replay")))
        for h, v in data.items():
            with (restore / f"{FILES[h]}.json").open("xb") as f:
                f.write(bytes_of(v))
    print(
        "Verified 4,608 replies, all paired edits, keys, decisions, three original runs and a separate 16-prompt replay."
    )


def tokenize(folders):
    verify_runs.tokenize(folders, keys(), load, check_tokens)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restore", type=Path)
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN", "SMOL"))
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizers:
        tokenize(args.tokenizers)
