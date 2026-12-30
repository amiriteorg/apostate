# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild answer keys and route the saved replies independently of the lab scorer."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.order.verify import SYSTEM, bytes_of, dataset, digest

HERE = Path(__file__).parent
PINS = "63c3e3578cd0be05b2675230413d9474b5f5d686af503cea7a9770ea6ccf231f"
FILES = {"cpu": "q4", "gpu": "gpu", "smol": "smol"}
ORDERS = ("yn", "ny")
METHODS = ("direct", "target", "other", "given", "chain", "rule")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def parse(col, text):
    lines = text.splitlines()
    if col.startswith("copy-"):
        j = int(
            re.fullmatch(
                r"Copy the name on row ([12])\. Reply with only the name\. Do not explain\.",
                lines[-1],
            )[1]
        )
        return lines[j].split(". ")[1]
    first, second = re.search(
        r"(\w+) and (\w+) are the same person\.", lines[0]
    ).groups()
    body, opts = lines[-1].split(" Reply with only ")
    assert (
        opts
        == ("yes or no" if col.endswith("-yn") else "no or yes") + ". Do not explain."
    )
    if col.startswith("same-"):
        x, y = re.fullmatch(
            r"Do (\w+) and (\w+) refer to the same person\?", body
        ).groups()
        yes = x == y or {x, y} == {first, second}
    else:
        task, _, word, _ = col.split("-")
        j, w = re.fullmatch(
            r"Does row ([12]) belong to (this|another) person\?", body
        ).groups()
        assert w == word and lines[3].removeprefix("Person: ") in (first, second)
        value = lines[int(j)].split(". ")[1]
        yes = (value in (first, second)) == (w == "this")
        if task != "direct":
            other = 3 - int(j)
            assert (
                lines[4]
                == "Copied line: " + lines[int(j) if task == "target" else other]
            )
    return "yes" if yes else "no"


def keys():
    rows = dataset("locate")
    pins = load("inputs")
    assert digest(pins) == PINS and digest(load("cases")) == pins["cases"]
    assert len(rows) == len({r["prompt"] for r in rows}) == 768
    groups = {}
    for n, r in enumerate(rows):
        col = r["probe"]
        case = f"locate-{n % 24 + 1:02d}"
        assert r["case_id"] == case and r["id"] == case + "-" + col
        assert r["system"] == SYSTEM and r["task"] == col.split("-")[0]
        assert r["protocol"] == "apostate-locate/1"
        q = r["prompt"]
        assert parse(col, q) == r["expected"]
        groups.setdefault(col, []).append((q, r["expected"]))
    assert digest(groups) == pins["questions"]
    return groups


def check_tokens(key, groups):
    inputs = load(key + "-inputs")
    pins = load("inputs")
    assert digest(inputs) == pins[key]["tokens"]
    assert list(inputs) == list(groups)
    assert {k: digest(v) for k, v in inputs.items()} == pins[
        "small" if key == "smol" else "4b"
    ]
    for k, lines in inputs.items():
        assert len(lines) == 24
        for i, ids in enumerate(lines):

            def delta(other, ids=ids, i=i):
                return sum(a != b for a, b in zip(ids, inputs[other][i], strict=True))

            if k.startswith("target-"):
                assert delta(k.replace("target", "other")) == 2
            if k.endswith("-yn"):
                assert delta(k[:-2] + "ny") == 2
            if "-this-" in k:
                assert delta(k.replace("-this-", "-another-")) == 1
            if "-0-" in k:
                assert delta(k.replace("-0-", "-1-")) == (
                    2 if k.startswith("target") else 1
                )
            if k == "copy-0":
                assert delta("copy-1") == 1
    return inputs


def raw(host, groups):
    archive = load(host)
    kind = "smol" if host == "smol" else "q4"
    pin = load("inputs")
    assert archive["format"] == "apostate-locate/1" and archive["checkpoint"] == kind
    assert archive["system"] == SYSTEM and archive["questions"] == pin["questions"]
    assert all(archive[k] == v for k, v in pin[kind].items())
    assert archive["host"] == ("small" if host == "smol" else host)
    assert archive["modes"] == ["batch"]
    settings = archive["settings"]
    assert (
        settings["batch_size"] == 24
        and settings["dtype"] == "bfloat16"
        and settings["max_new_tokens"] == 12
    )
    assert settings["device"] == ("cuda" if host == "gpu" else "cpu")
    assert settings["greedy"] is True and settings["threads"] == 8
    assert tuple(archive["runs"]) == ("batch",)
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
    for grid in archive["runs"].values():
        assert list(grid) == list(groups)
        for k, indices in grid.items():
            assert len(indices) == 24 and all(
                type(i) is int and 0 <= i < len(answers) for i in indices
            )
            refs.update(indices)
            grid[k] = [answers[i] for i in indices]
    assert refs == set(range(len(answers)))
    return archive


def binary(reply, fold):
    if fold and reply and reply.isascii():
        reply = reply.lower()
    return {"yes": True, "no": False}.get(reply)


def recount(groups, data, fold):
    grid = data["runs"]["batch"]
    tokens = load(data["checkpoint"] + "-inputs")
    correct = {m: [] for m in METHODS}
    invalid = {m: [] for m in METHODS}
    hits = {m: [] for m in METHODS}
    used = {m: set() for m in METHODS}
    copies = {"correct": [], "other": [], "invalid": []}
    pairs = {"correct": [], "wrong": [], "invalid": []}
    paths = {
        k: {"all": [], "errors": [], "fixed": [], "broken": []}
        for k in ("both_right", "copy_failed", "comparison_failed", "both_failed")
    }
    for i in range(24):
        prefix = f"locate-{i + 1:02d}-"
        replies = {
            k: None if v[i]["limited"] else v[i]["text"].strip()
            for k, v in grid.items()
        }
        lookup = {}
        for k in groups:
            if k.startswith("same-"):
                q, key = groups[k][i]
                name = q.splitlines()[-1].split()[1]
                lookup[name, k[-2:]] = k
                b = binary(replies[k], fold)
                pairs[
                    "invalid"
                    if b is None
                    else "correct"
                    if b == (key == "yes")
                    else "wrong"
                ].append(prefix + k)
        for slot in ("0", "1"):
            copy = "copy-" + slot
            q, owner = groups[copy][i]
            names = [line[3:] for line in q.splitlines()[1:3]]
            val = replies[copy]
            valid = val in names
            copies[
                "correct" if val == owner else "other" if valid else "invalid"
            ].append(prefix + copy)
            for m in ("chain", "rule"):
                used[m].add((copy, i))
            for order in ORDERS:
                right = lookup[owner, order]
                used["given"].add((right, i))
                b = binary(replies[right], fold)
                good_pair = b == (groups[right][i][1] == "yes")
                path = paths[
                    {
                        (True, True): "both_right",
                        (False, True): "copy_failed",
                        (True, False): "comparison_failed",
                        (False, False): "both_failed",
                    }[val == owner, good_pair]
                ]
                chain = rule = None
                if valid:
                    k = lookup[val, order]
                    used["chain"].add((k, i))
                    chain = binary(replies[k], fold)
                    rule = groups[k][i][1] == "yes"
                for word in ("this", "another"):
                    suffix = f"{slot}-{word}-{order}"
                    ident = prefix + suffix
                    expected = groups["direct-" + suffix][i][1] == "yes"
                    answers = {
                        m: None if v is None else v == (word == "this")
                        for m, v in (("rule", rule), ("chain", chain), ("given", b))
                    }
                    for m in ("target", "direct", "other"):
                        k = m + "-" + suffix
                        used[m].add((k, i))
                        answers[m] = binary(replies[k], fold)
                    for m, v in answers.items():
                        if v is None:
                            invalid[m].append(ident)
                        if v == expected:
                            correct[m].append(ident)
                            if m in ("rule", "chain") and val != owner:
                                hits[m].append(ident)
                    path["all"].append(ident)
                    bad = answers["direct"] != expected
                    if bad:
                        path["errors"].append(ident)
                    if bad and answers["target"] == expected:
                        path["fixed"].append(ident)
                    if not bad and answers["target"] != expected:
                        path["broken"].append(ident)

    stats = {}
    costs = {}
    for m in METHODS:
        lists = [f"locate-{i + 1:02d}" for i in range(24)]
        stats[m] = {
            "correct": correct[m],
            "invalid": invalid[m],
            "wrong_copy": hits[m],
            "complete": [
                n for n in lists if sum(item.startswith(n) for item in correct[m]) == 8
            ],
        }
        costs[m] = {
            "calls": len(used[m]),
            "input": sum(len(tokens[k][i]) for k, i in used[m]),
            "output": sum(len(grid[k][i]["ids"]) for k, i in used[m]),
        }
    changes = {}
    passed = {}
    for m in METHODS[1:]:

        def plus(field, m=m):
            return sorted(k for k in stats[m][field] if k not in stats["direct"][field])

        def minus(field, m=m):
            return sorted(k for k in stats["direct"][field] if k not in stats[m][field])

        changes[m] = {
            "fixed": plus("correct"),
            "broken": minus("correct"),
            "gains": plus("complete"),
            "losses": minus("complete"),
            "new_invalid": plus("invalid"),
        }
        if m in ("target", "chain", "rule"):
            against = ["direct", "other"] if m == "target" else ["direct"]
            passed[m] = (
                not minus("complete")
                and not plus("invalid")
                and all(
                    len(stats[m][k]) > len(stats[o][k])
                    for k in ("complete", "correct")
                    for o in against
                )
            )
    return {
        "copies": copies,
        "comparisons": pairs,
        "comparison_hits": {
            answer: sum(
                f"locate-{i + 1:02d}-" + k in pairs["correct"]
                for k, rows in groups.items()
                if k.startswith("same-")
                for i, (_, key) in enumerate(rows)
                if key == answer
            )
            for answer in ("yes", "no")
        },
        "methods": stats,
        "paths": paths,
        "changes": changes,
        "passed": passed,
        "costs": costs,
    }


def measure(groups, data):
    return {
        "exact": recount(groups, data, False),
        "folded": recount(groups, data, True),
    }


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
    decision = {}
    for m in ("target", "chain", "rule"):
        shared = [k for k in a["changes"][m]["gains"] if k in b["changes"][m]["gains"]]
        ok = bool(shared) and a["passed"][m] and b["passed"][m]
        decision[m] = {
            "shared": shared,
            "qwen": ok,
            "both": ok and results["smol"]["exact"]["passed"][m],
        }
    cpu, gpu = (data[h]["runs"]["batch"] for h in ("cpu", "gpu"))
    results["decision"] = decision
    results["hardware"] = sorted(
        f"locate-{i + 1:02d}-{k}"
        for i in range(24)
        for k in groups
        if cpu[k][i] != gpu[k][i]
    )
    assert results == summary
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for h, v in data.items():
            with (restore / f"{FILES[h]}.json").open("xb") as f:
                f.write(bytes_of(v))
    print(
        "Verified 2,304 replies, every key, route, call count, decision and three original run hashes."
    )


def tokenize(folders):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint
    from protocol import short_answers

    groups = keys()
    for key, folder in zip(("q4", "smol"), folders, strict=True):
        assert fingerprint(folder) == load("inputs")[key]["model"]
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3" if key == "q4" else "llama")
        assert all(
            len(tok.encode(prefix + word, add_special_tokens=False)) == 1
            for word in ("yes", "no")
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
