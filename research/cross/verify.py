# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the six matched inputs from the two public exports and audit every pass."""

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import verify_runs
from research.order.verify import SYSTEM, bytes_of, dataset, digest
from research.scope import verify as prior

HERE = Path(__file__).parent
PINS = "0f331a521815ebb8faa568c5aa7cb7e0cacfa306eddee3e1563b686daf69c1c2"
ARMS = ("original", "selected", "restored")
DOCS = ("document", "lines", "headed")
CELLS = [f"{d}-{q}" for d in DOCS for q in ("local", "common")]
REUSED = {"document-local": "", "lines-common": "reference"}


def load(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def keys():
    pins = load("inputs")
    tokens = load("tokens")
    original = prior.load("tokens")
    assert (
        digest(pins) == PINS and set(tokens) == set(pins) == set(CELLS) - REUSED.keys()
    )
    headers = [
        "Summer camp album notes",
        "Game night recap",
        "Library updates",
        "Pool members",
        "Chess club list",
        "Residents",
    ]
    left = prior.keys()
    right = prior.keys("reference")
    source = dataset("cross")
    exported = {(r["cell"], r["request_id"]): r for r in source}
    used = {r["prompt"] for r in dataset("scope")}
    assert len(source) == len(exported) == 960
    rows = {"document-local": left}
    for cell in CELLS[1:]:
        data = deepcopy(left)
        for col, batch in data.items():
            n = int(col.split("-")[1])
            for i, r in enumerate(batch):
                if not r["edit"]:
                    if cell in pins:
                        assert tokens[cell][col][i] == original[col][i]
                    continue
                tag = r["id"]
                old = right[col][i]
                assert old["id"] == tag and old["expected"] == r["expected"]
                doc, _, q = r["prompt"].rpartition("\n")
                lines, _, common = old["prompt"].rpartition("\n")
                body = doc if cell.startswith("document") else lines
                if cell.startswith("headed"):
                    body = headers[n - 1] + "\n" + lines
                text = body + "\n" + (q if cell.endswith("local") else common)
                assert text not in used
                used.add(text)
                item = exported.pop((cell, tag))
                assert item == {
                    "id": f"cross-{cell}-{tag}",
                    "case_id": "scope-" + tag.split("-")[1],
                    "request_id": tag,
                    "cell": cell,
                    "batch": col,
                    "row": i + 1,
                    "protocol": "apostate-cross/1",
                    "system": SYSTEM,
                    "prompt": text,
                    "expected": r["expected"],
                }
                r["prompt"] = r["simple"] = item["prompt"]
            if cell in pins:
                assert len(tokens[cell][col]) == 24
                assert max(map(len, tokens[cell][col])) <= max(map(len, original[col]))
        if cell in pins:
            assert pins[cell] == {
                **prior.load("inputs"),
                "questions": digest(data),
                "tokens": digest(tokens[cell]),
            }
        else:
            assert data == right
        rows[cell] = data
    assert not exported
    return rows


def raw(host, cell, groups):
    if cell in REUSED:
        return prior.raw(host, groups, REUSED[cell])
    stem = f"{cell}-{host}"
    data = load(stem)
    assert (
        data["format"] == "apostate-cross/1"
        and data["cell"] == cell
        and data["system"] == SYSTEM
    )
    assert all(data[k] == v for k, v in load("inputs")[cell].items())
    return verify_runs.expand(
        host, data, load(stem + "-pieces"), dict.fromkeys(ARMS, groups)
    )


def differences(cells, arm):
    comparisons = {"question": {}, "record": {}}

    def delta(a, b):
        before = cells[a]["scores"][arm]["complete"]
        after = cells[b]["scores"][arm]["complete"]
        return {
            "gained": [t for t in after if t not in before],
            "lost": [t for t in before if t not in after],
            "net": len(after) - len(before),
        }

    for name in CELLS:
        record, question = name.split("-")
        if question == "common":
            comparisons["question"][record] = delta(record + "-local", name)
        if record != "document":
            comparisons["record"][name] = delta("document-" + question, name)
    comparisons["only_both"] = {}
    for doc in ("lines", "headed"):
        alternatives = ("document-local", "document-common", doc + "-local")
        comparisons["only_both"][doc] = [
            k
            for k in cells[doc + "-common"]["scores"][arm]["complete"]
            if not any(
                k in cells[other]["scores"][arm]["complete"] for other in alternatives
            )
        ]
    return comparisons


def verify(summary, restore=None):
    rows = keys()
    hashes = load("raw")
    files = {}
    results = {}
    for h, stem in prior.FILES.items():
        cells = {}
        shifts = {}
        ok = True
        net = {}
        for cell, groups in rows.items():
            data = raw(h, cell, groups)
            blob = bytes_of(data)
            if cell in REUSED:
                expected = prior.load("raw", REUSED[cell])[stem + ".json"]
            else:
                expected = hashes[cell + "-" + h + ".json"]
            assert hashlib.sha256(blob).hexdigest() == expected
            files[(cell, stem)] = blob
            runs = {k: data["runs"][k] for k in ARMS}
            measured = prior.measure(groups, {"runs": runs})
            for delta in measured["changes"].values():
                del delta["transfer"], delta["better_templates"]
            cells[cell] = measured
            gained = measured["changes"]["selected"]["complete"]
            net[cell] = len(gained["gained"]) - len(gained["lost"])
            shifts[cell] = []
            if cell == "document-local":
                source = runs["original"]
            for col, group in groups.items():
                for j, row in enumerate(group):
                    original = runs["original"][col][j]
                    if original != runs["restored"][col][j]:
                        ok = False
                    if not row["edit"]:
                        if original != runs["selected"][col][j]:
                            ok = False
                        if original != source[col][j]:
                            shifts[cell].append(row["id"])
            shifts[cell].sort()
        results[h] = {
            "cells": cells,
            "baseline_control_changes": shifts,
            "isolated": ok,
            "edit_net": net,
            "contrasts": {arm: differences(cells, arm) for arm in ARMS[:2]},
        }
    assert set(hashes) == {
        f"{c}-{h}.json" for c in CELLS if c not in REUSED for h in prior.FILES
    }
    decision = {}
    for arm in ARMS[:2]:
        changes = [r["contrasts"][arm] for r in results.values()]
        choice = "mixed"
        if all(
            d["record"][k]["net"] > max(0, d["question"]["document"]["net"])
            for d in changes
            for k in ("lines-local", "headed-local")
        ):
            choice = "record"
        if all(
            d["question"]["document"]["net"] > max(0, d["record"][k]["net"])
            for d in changes
            for k in ("lines-local", "headed-local")
        ):
            choice = "question"
        decision[arm] = (
            choice if all(r["isolated"] for r in results.values()) else "withheld"
        )
    assert {**results, "decision": decision} == summary
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for cell in CELLS:
            (restore / cell).mkdir()
        for (cell, stem), blob in files.items():
            with (restore / cell / (stem + ".json")).open("xb") as f:
                f.write(blob)
    print(
        "Verified 6,912 new replies and 3,456 reused replies, all keys, paired gains and losses, and both decisions."
    )


def tokenize(folder):
    prior.tokenize(folder)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True
    )
    ids = load("tokens")
    for cell, groups in keys().items():
        if cell in REUSED:
            continue
        for col, group in groups.items():
            texts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": r["prompt"]},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for r in group
            ]
            assert tok(texts, add_special_tokens=False)["input_ids"] == ids[cell][col]
        for host in prior.FILES:
            for answer in load(f"{cell}-{host}")["answers"]:
                assert (
                    tok.decode(answer["ids"], skip_special_tokens=True)
                    == answer["text"]
                )
    print("Rechecked the four new sets of input tokens and replies.")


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
