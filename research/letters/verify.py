# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the keys, decode token IDs and score the six formats without the lab scorer."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.order.verify import SYSTEM, bytes_of, dataset, digest

HERE = Path(__file__).parent
PINS = "8f4ae1df2ea6236e1455151d05c7afb95964f1d449043593d9b26ec588981d90"
FILES = {"cpu": "q4", "gpu": "gpu", "smol": "smol"}
ARMS = ("original", "plain", "project", "restored")
CODES = ("a", "b", "plain")
ORDERS = ("yn", "ny")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def truth(body):
    if body.startswith("Is the word"):
        x, y = re.fullmatch(
            r'Is the word "(\w+)" identical to the word "(\w+)"\?', body
        ).groups()
        return "word", x == y
    if body.startswith("Is "):
        x, y, z = map(
            int, re.fullmatch(r"Is (\d+) plus (\d+) equal to (\d+)\?", body).groups()
        )
        return "sum", x + y == z
    header, x, y, who, query = body.splitlines()
    a, b = re.search(r"(\w+) and (\w+) are the same person\.", header).groups()
    assert who == "Person: " + a or who == "Person: " + b
    j, word = re.fullmatch(
        r"Does row ([12]) belong to (this|another) person\?", query
    ).groups()
    owner = (x, y)[int(j) - 1].split(". ")[1]
    return "rows", (owner in (a, b)) == (word == "this")


def keys():
    rows = dataset("letters")
    assert len(rows) == len({r["prompt"] for r in rows}) == 864
    pins = load("inputs")
    assert digest(pins) == PINS and digest(load("cases")) == pins["cases"]
    old = load("../order/cases")
    for k in ("topics", "people"):
        assert not set(old[k]) & set(load("cases")[k])
    groups = {}
    questions = {}
    for n, r in enumerate(rows):
        i = n % 24
        case = f"letters-{i + 1:02d}"
        assert (
            r["case_id"] == case
            and r["protocol"] == "apostate-letters/1"
            and r["system"] == SYSTEM
        )
        col = r["id"].removeprefix(case + "-")
        probe, code, order = col.split("-")
        assert code == r["code"] and order == r["order"]
        qid = case + "-" + probe
        assert r["question_id"] == qid and r["id"] == qid + "-" + code + "-" + order
        if code == "plain":
            body, end = r["prompt"].rsplit(" Reply with only ", 1)
            first, second = re.fullmatch(
                r"(yes|no) or (yes|no)\. Do not explain\.", end
            ).groups()
            legend = {"yes": "yes", "no": "no"}
        else:
            body, end = r["prompt"].rsplit(" Use ", 1)
            a, first, b, second = re.fullmatch(
                r"([AB]) for (yes|no) and ([AB]) for (yes|no)\. Reply with only the letter\. Do not explain\.",
                end,
            ).groups()
            legend = {first: a, second: b}
            assert a != b and legend["yes"].lower() == code
        assert first != second and order == first[0] + second[0]
        task, ok = truth(body)
        key = "yes" if ok else "no"
        assert task == r["task"] and legend[key] == r["expected"]
        bucket = groups.setdefault(col, [])
        assert len(bucket) == i
        bucket.append([r["prompt"], r["expected"]])
        assert questions.setdefault(qid, (task, key, body)) == (task, key, body)
    assert len(questions) == 144 and digest(groups) == pins["questions"]
    for k, values in groups.items():
        assert sorted(Counter(v[1] for v in values).values()) == [12, 12]
    return groups, questions


def check_tokens(key, groups):
    inputs = load(key + "-inputs")
    assert digest(inputs) == load("inputs")[key]["tokens"]
    assert inputs.keys() == groups.keys()
    for col, lines in inputs.items():
        probe, code, order = col.split("-")
        assert len(lines) == 24
        for i, tokens in enumerate(lines):

            def distance(k, i=i, tokens=tokens):
                return sum(x != y for x, y in zip(tokens, inputs[k][i], strict=True))

            rev = order[::-1]
            if code == "plain":
                assert distance(f"{probe}-plain-{rev}") == 2
                assert len(inputs[f"{probe}-a-{order}"][i]) == len(tokens) + 8
            else:
                other = "b" if code == "a" else "a"
                assert distance(f"{probe}-{other}-{order}") == 2
                assert distance(f"{probe}-{code}-{rev}") == 4
                assert distance(f"{probe}-{other}-{rev}") == 2
            if probe[-1] in "12":
                assert distance(f"{probe[:-1]}{3 - int(probe[-1])}-{code}-{order}") == 1
    return inputs


def raw(host, groups):
    archive = load(host)
    kind = "smol" if host == "smol" else "q4"
    pin = load("inputs")
    assert archive["format"] == "apostate-letters/1" and archive["checkpoint"] == kind
    assert archive["system"] == SYSTEM and archive["questions"] == pin["questions"]
    assert all(archive[k] == v for k, v in pin[kind].items())
    assert (
        archive["edit"]
        == hashlib.sha256(
            (HERE.parent / "order" / (kind + ".safetensors")).read_bytes()
        ).hexdigest()
    )
    settings = archive["settings"]
    assert (
        settings["batch_size"] == 24
        and settings["dtype"] == "bfloat16"
        and settings["max_new_tokens"] == 12
    )
    assert settings["device"] == ("cuda" if host == "gpu" else "cpu")
    assert settings["greedy"] is True and settings["threads"] == 8
    assert tuple(archive["runs"]) == ARMS
    stops = archive["eos"]
    if isinstance(stops, int):
        stops = [stops]
    assert stops == ([2] if kind == "smol" else [151645, 151643])
    pieces = load(host + "-pieces")
    answers = archive.pop("answers")
    used = set()
    for r in answers:
        ids = r["ids"]
        assert set(r) == {"ids", "limited", "text"} and 1 <= len(ids) <= 12
        assert all(type(i) is int and i >= 0 for i in ids) and set(ids[:-1]).isdisjoint(
            stops
        )
        assert r["limited"] is (ids[-1] not in stops)
        assert not r["limited"] or len(ids) == 12
        assert (
            bytes(b for i in ids for b in pieces[str(i)]).decode(errors="replace")
            == r["text"]
        )
        used.update(map(str, ids))
    assert set(pieces) == used
    refs = set()
    for arm, grid in archive["runs"].items():
        cols = [col for col in groups if ("-plain-" in col) == (arm == "plain")]
        assert list(grid) == list(cols)
        for k, indices in grid.items():
            assert len(indices) == 24 and all(
                type(i) is int and 0 <= i < len(answers) for i in indices
            )
            refs.update(indices)
            grid[k] = [answers[i] for i in indices]
    assert refs == set(range(len(answers)))
    return archive


def flatten(grid):
    return {
        f"letters-{i + 1:02d}-{col}": r
        for col, group in grid.items()
        for i, r in enumerate(group)
    }


def changed(a, b):
    one, two = flatten(a), flatten(b)
    assert one.keys() == two.keys()
    return sorted(k for k, r in one.items() if r["ids"] != two[k]["ids"])


def recount(questions, grid, plain, folded):
    def pairs():
        return {"right": [], "wrong": [], "invalid": [], "flips": []}

    def category(outcomes):
        if None in outcomes:
            return "invalid"
        return ("wrong", "flips", "right")[sum(outcomes)]

    answers = flatten(grid)
    codes = ("plain",) if plain else ("a", "b")
    result = {
        code: {
            "rows": [],
            "sum": [],
            "word": [],
            "invalid": [],
            "second": [],
            "complete": [],
            "order": pairs(),
        }
        for code in codes
    }
    mapping = pairs()
    for qid, (task, truth_key, _) in sorted(questions.items(), key=lambda x: x[0][:10]):
        hits = {}
        for code in codes:
            s = result[code]
            for order in ORDERS:
                tag = qid + "-" + order
                row = answers[f"{qid}-{code}-{order}"]
                v = row["text"].strip()
                if folded and v.isascii():
                    v = v.lower() if plain else v.upper()
                yes, no = {"plain": ("yes", "no"), "a": ("A", "B"), "b": ("B", "A")}[
                    code
                ]
                valid = not (row["limited"] or row.get("status")) and v in (yes, no)
                point = None
                if valid:
                    point = (v == yes) == (truth_key == "yes")
                    if point:
                        s[task].append(tag)
                    if task == "rows" and (v == yes) == (order == "ny"):
                        s["second"].append(tag)
                else:
                    s["invalid"].append(tag)
                hits[code, order] = point
            if task == "rows":
                result[code]["order"][category([hits[code, o] for o in ORDERS])].append(
                    qid
                )
        if task == "rows" and not plain:
            for o in ORDERS:
                mapping[category([hits[c, o] for c in codes])].append(qid + "-" + o)
    for code in codes:
        s = result[code]
        counts = Counter(x[:10] for x in s["order"]["right"])
        s["complete"] = sorted(k for k, n in counts.items() if n == 4)
    if not plain:
        result["both"] = sorted(
            set(result["a"]["complete"]).intersection(result["b"]["complete"])
        )
        result["mapping"] = mapping
    return result


def compare(original, new):
    result = {}
    for task in ("rows", "sum", "word", "complete"):
        a, b = original[task], new[task]
        result[task] = {
            "gained": sorted(k for k in b if k not in a),
            "lost": sorted(k for k in a if k not in b),
        }
    result["new_invalid"] = sorted(
        k for k in new["invalid"] if k not in original["invalid"]
    )
    result["pass"] = (
        set(original["complete"]) < set(new["complete"])
        and len(result["rows"]["gained"]) >= len(result["rows"]["lost"])
        and set(original["word"] + original["sum"]) <= set(new["word"] + new["sum"])
        and set(new["invalid"]) <= set(original["invalid"])
    )
    return result


def measure(questions, raw):
    runs = raw["runs"]
    inputs = load(raw["checkpoint"] + "-inputs")
    result = {}
    for mode in ("scores", "folded"):
        result[mode] = {
            arm: recount(questions, runs[arm], arm == "plain", mode == "folded")
            for arm in ARMS[:-1]
        }
    costs = {}
    for arm, grid in runs.items():
        costs[arm] = {}
        for col, lines in grid.items():
            code = col.split("-")[1]
            c = costs[arm].setdefault(code, {"calls": 0, "input": 0, "output": 0})
            c["calls"] += len(lines)
            c["input"] += sum(map(len, inputs[col]))
            c["output"] += sum(len(r["ids"]) for r in lines)
    recovery = changed(runs["restored"], runs["original"])
    stats = result["scores"]
    changes, passed = {}, {}
    for arm in ("plain", "project"):
        changes[arm] = {
            k: compare(
                stats["original"][k], stats[arm]["plain" if arm == "plain" else k]
            )
            for k in ("a", "b")
        }
        passed[arm] = all(x["pass"] for x in changes[arm].values()) and (
            arm != "project" or not recovery
        )
    return {
        **result,
        "costs": costs,
        "recovery": recovery,
        "changes": changes,
        "passed": passed,
    }


def verify(summary, restore=None):
    groups, questions = keys()
    for key in ("q4", "smol"):
        check_tokens(key, groups)
    hashes = load("raw")
    assert set(hashes) == {f"{v}.json" for v in FILES.values()}
    data = {h: raw(h, groups) for h in FILES}
    results = {}
    for h, v in data.items():
        assert hashlib.sha256(bytes_of(v)).hexdigest() == hashes[FILES[h] + ".json"]
        results[h] = measure(questions, v)
        assert results[h] == summary[h], h
    decision = {}
    for method in ("plain", "project"):
        gained = [
            k
            for h in ("cpu", "gpu")
            for ch in results[h]["changes"][method].values()
            for k in ch["complete"]["gained"]
        ]
        shared = sorted(k for k, n in Counter(gained).items() if n == 4)
        qwen = (
            bool(shared)
            and results["cpu"]["passed"][method]
            and results["gpu"]["passed"][method]
        )
        decision[method] = {
            "shared": shared,
            "qwen": qwen,
            "both": qwen and results["smol"]["passed"][method],
        }
    results["decision"] = decision
    results["hardware"] = {
        arm: changed(data["cpu"]["runs"][arm], data["gpu"]["runs"][arm]) for arm in ARMS
    }
    assert results == summary
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for h, v in data.items():
            with (restore / f"{FILES[h]}.json").open("xb") as f:
                f.write(bytes_of(v))
    print(
        "Verified 6,048 replies, 864 prompts, two label assignments, both decisions and three original run hashes."
    )


def tokenize(folders):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint
    from protocol import short_answers

    groups, _ = keys()
    for key, folder in zip(("q4", "smol"), folders, strict=True):
        assert fingerprint(folder) == load("inputs")[key]["model"]
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3" if key == "q4" else "llama")
        assert all(
            len(tok.encode(prefix + word, add_special_tokens=False)) == 1
            for word in ("A", "B", "yes", "no")
            for prefix in ("", " ")
        )
        ids = check_tokens(key, groups)
        for col, rows in groups.items():
            prompts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": q},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for q, _ in rows
            ]
            assert tok(prompts, add_special_tokens=False)["input_ids"] == ids[col]
        for host in ("cpu", "gpu") if key == "q4" else ("smol",):
            for reply in load(host)["answers"]:
                assert (
                    tok.decode(reply["ids"], skip_special_tokens=True) == reply["text"]
                )
        print("Checked all prompts, replies and checkpoint files for", key)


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
