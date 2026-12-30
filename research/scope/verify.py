# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the request masks, keys, answer tokens and decisions without running a model."""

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
FILES = {"cpu": "q4", "gpu": "gpu"}
PINS = {
    "": "2655393d94e487fc67dbfd49accb1e3716867b7ebdafbab4a1488704e0dbad5f",
    "reference": "e974c089500056ab2590c62ca61455ce6f40e0abc0a1387037c5b66450274900",
}


def load(name, folder=""):
    return json.loads((HERE / folder / (name + ".json")).read_bytes())


def truth(tag, text, doc, i):
    kind = tag.split("-")[0]
    if kind == "copy":
        return text.splitlines()[1].split()[1]
    if kind == "sum":
        a, b, c = map(int, re.findall(r"\d+", text))
        yes = a + b == c
    elif kind == "compare":
        a, b = map(int, re.findall(r"\d+", text))
        yes = a > b
    elif kind == "mention":
        record, q = text.rsplit("\n", 1)
        name = re.search(r"name (\w+)\?", q)[1]
        yes = name in re.findall(r"\w+", record)
    else:
        _, _, a, b, order = tag.split("-")
        x, y, z, w = doc["names"][i % 4]
        if (int(a) + i) % 2:
            y, w = w, y
        if b == "1":
            if i // 4 % 2:
                z, w = w, z
            else:
                x, y = y, x
        block = doc["document"].format(a=x, b=y, c=z, d=w)
        query = text.removeprefix(block + "\n")
        assert query != text and query.endswith(
            {"yn": "yes or no", "ny": "no or yes"}[order] + ". Do not explain."
        )
        names = {x, y, z, w} & set(re.findall(r"\w+", query))
        assert len(names) == 2
        yes = names in ({x, y}, {z, w})
    return "yes" if yes else "no"


def keys(folder=""):
    pin = load("inputs", folder)
    docs = load("documents")
    assert digest(pin) == PINS[folder] and digest(docs) == pin["documents"]
    assert (
        pin["edit"]
        == hashlib.sha256(
            (HERE.parent / "switch/readout.safetensors").read_bytes()
        ).hexdigest()
    )
    new = {n.casefold() for doc in docs for row in doc["names"] for n in row}
    old = {
        n.casefold()
        for study in ("pairs", "switch", "switch/lift")
        for row in load("cases", HERE.parent / study)
        for n in row
    }
    assert len(new) == 96 and not new & old
    source = dataset("scope")
    assert (
        len(source)
        == len({r["id"] for r in source})
        == len({r["prompt"] for r in source})
        == 480
    )
    groups = {}
    entries = {}
    for item in source:
        col = item["batch"]
        tag = item["request_id"]
        i = int(tag.split("-")[1]) - 1
        doc = docs[i // 4]
        word = item["wording"]
        assert item["template"] == doc["title"] and item["system"] == SYSTEM
        assert (
            item["id"] == "scope-" + tag + "-" + word
            and item["case_id"] == f"scope-{i + 1:02d}"
        )
        assert item["protocol"] == "apostate-scope/1"
        assert item["selected"] is tag.startswith("name-")
        text = item["prompt"]
        key = truth(tag, text, doc, i)
        assert item["expected"] == key
        if word == "prompt":
            assert tag not in entries
            row = {
                "id": tag,
                "edit": item["selected"],
                "prompt": text,
                "simple": text,
                "expected": key,
            }
            groups.setdefault(col, []).append(row)
            entries[tag] = row
        else:
            assert (
                word == "simple"
                and item["selected"]
                and entries[tag]["expected"] == key
            )
            entries[tag]["simple"] = text
        assert groups[col][item["row"] - 1] is entries[tag]
    assert len(entries) == 288 and len(groups) == 12
    primary = load("tokens")
    ids = load("tokens", folder)
    assert digest(ids) == pin["tokens"]
    for k, batch in groups.items():
        assert (
            len(batch) == 24
            and sum(v["edit"] for v in batch) == 16
            and len(primary[k]) == 48
        )
        assert len(ids[k]) == (24 if folder else 48) and max(map(len, ids[k])) <= max(
            map(len, primary[k])
        )
        for j, r in enumerate(batch):
            assert (primary[k][j] != primary[k][24 + j]) == r["edit"]
            if not r["edit"]:
                assert ids[k][j] == primary[k][j]
            elif folder:
                _, n, a, b, order = r["id"].split("-")
                i = int(n) - 1
                names = docs[i // 4]["names"][i % 4]
                x, y, z, w = names
                q = (0, 2, 1, 3)[i % 4]
                left, right = names[q], names[(q + 1) % 4]
                if i // 2 % 2:
                    left, right = right, left
                if (int(a) + i) % 2:
                    y, w = w, y
                if b == "1" and i // 4 % 2:
                    z, w = w, z
                elif b == "1":
                    x, y = y, x
                assert (r["expected"] == "yes") == ({left, right} in ({x, y}, {z, w}))
                choices = "yes or no" if order == "yn" else "no or yes"
                r["prompt"] = r["simple"] = (
                    f"Two people each use two names. Each numbered line lists the names of one person.\n1. {x} and {y}\n2. {z} and {w}\nAre {left} and {right} listed for the same person? Reply with only {choices}. Do not explain."
                )
    assert digest(groups) == pin["questions"]
    return groups


def raw(host, groups, folder=""):
    data = load(host, folder)
    pin = load("inputs", folder)
    assert data["format"] == (
        "apostate-scope-reference/1" if folder else "apostate-scope/1"
    )
    assert all(data[k] == v for k, v in pin.items()) and data["system"] == SYSTEM
    arms = (
        ("original", "selected", "restored")
        if folder
        else ("original", "simple", "selected", "always", "restored")
    )
    return verify_runs.expand(
        host, data, load(host + "-pieces", folder), dict.fromkeys(arms, groups)
    )


def measure(groups, data):
    scores = {}
    tokens = {}
    ids = set()
    for arm, grid in data["runs"].items():
        correct, invalid, controls = [], [], []
        tokens[arm] = {}
        for col, batch in grid.items():
            for reply, r in zip(batch, groups[col], strict=True):
                tag = r["id"]
                tokens[arm][tag] = reply["ids"]
                value = "" if reply["limited"] else reply["text"].strip()
                if r["edit"]:
                    ids.add(tag)
                    if value not in ("yes", "no"):
                        invalid.append(tag)
                if value == r["expected"]:
                    (correct if r["edit"] else controls).append(tag)
        passed = [
            f"name-{i:02d}"
            for i in range(1, 25)
            if sum(t.split("-")[1] == f"{i:02d}" for t in correct) == 8
        ]
        counts = [sum((int(q[-2:]) - 1) // 4 == j for q in passed) for j in range(6)]
        scores[arm] = {
            "correct": sorted(correct),
            "complete": passed,
            "invalid": sorted(invalid),
            "controls": sorted(controls),
            "templates": counts,
        }
    base = scores["original"]
    changes = {}
    for arm, s in scores.items():
        if arm == "original":
            continue
        d = {}
        for k in ("correct", "invalid", "complete", "controls"):
            d[k] = {
                "gained": [t for t in s[k] if t not in base[k]],
                "lost": [t for t in base[k] if t not in s[k]],
            }
        changes[arm] = d
        diff = [t for t in tokens[arm] if tokens[arm][t] != tokens["original"][t]]
        d["changed_names"] = sorted(t for t in diff if t in ids)
        d["changed_controls"] = sorted(t for t in diff if t not in ids)
        d["better_templates"] = sum(
            a > b for a, b in zip(s["templates"], base["templates"], strict=True)
        )
        d["transfer"] = (
            d["better_templates"] >= 4
            and set(base["complete"]) <= set(s["complete"])
            and len(s["correct"]) > len(base["correct"])
            and set(s["invalid"]) <= set(base["invalid"])
        )
    result = {"scores": scores, "changes": changes}
    if "always" in scores:
        bad = sorted(t for t in ids if tokens["selected"][t] != tokens["always"][t])
        result["selected_mismatches"] = bad
        result["isolated"] = (
            not bad
            and not changes["selected"]["changed_controls"]
            and tokens["original"] == tokens["restored"]
        )
    return result


def verify(summary, restore=None):
    results = {}
    files = {}
    for folder in PINS:
        rows = keys(folder)
        hashes = load("raw", folder)
        part = {}
        for h, stem in FILES.items():
            raw_data = raw(h, rows, folder)
            blob = bytes_of(raw_data)
            assert hashlib.sha256(blob).hexdigest() == hashes[stem + ".json"]
            files[(folder, stem)] = blob
            part[h] = measure(rows, raw_data)
        if folder:
            results["reference"] = part
        else:
            results.update(part)
    a, b = results["cpu"], results["gpu"]
    x, y = a["changes"], b["changes"]
    shared = sorted(
        set(x["selected"]["changed_names"]) & set(y["selected"]["changed_names"])
    )
    selection = a["isolated"] and b["isolated"] and bool(shared)
    transfer = {}
    for arm in ("selected", "simple"):
        transfer[arm] = all(v[arm]["transfer"] for v in (x, y)) and any(
            t in y[arm]["complete"]["gained"] for t in x[arm]["complete"]["gained"]
        )
    preferred = (
        selection
        and transfer["selected"]
        and all(
            len(r["scores"]["simple"]["complete"])
            < len(r["scores"]["selected"]["complete"])
            for r in (a, b)
        )
    )
    results["decision"] = {
        "selection": selection,
        "shared_changes": shared,
        "transfer": transfer,
        "prefer_edit": preferred,
    }

    def net(v):
        change = v["changes"]["selected"]["complete"]
        return len(change["gained"]) - len(change["lost"])

    results["larger_on_reference"] = all(
        net(results[h]) < net(results["reference"][h]) for h in FILES
    )
    assert results == summary
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        (restore / "reference").mkdir()
        for (folder, stem), blob in files.items():
            with (restore / folder / (stem + ".json")).open("xb") as f:
                f.write(blob)
    print(
        "Verified 4,608 replies across four runs, answer keys, batch selections and decisions."
    )


def tokenize(folder):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint

    assert fingerprint(folder) == load("inputs")["model"]
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True
    )
    for study in PINS:
        ids = load("tokens", study)
        for k, batch in keys(study).items():
            fields = ("prompt",) if study else ("prompt", "simple")
            prompts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": r[field]},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for field in fields
                for r in batch
            ]
            assert tok(prompts, add_special_tokens=False)["input_ids"] == ids[k]
        for host in FILES:
            for r in load(host, study)["answers"]:
                assert tok.decode(r["ids"], skip_special_tokens=True) == r["text"]
    print("Rechecked the local checkpoint, prompts and replies for both studies.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restore", type=Path)
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizer:
        tokenize(args.tokenizer)
