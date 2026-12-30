# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct every changed input and score the raw replies without the study code."""

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import verify_runs
from research.cross import verify as previous
from research.order.verify import SYSTEM, bytes_of, dataset, digest
from research.scope import verify as original

HERE = Path(__file__).parent
PINS = "c5ff52b583feb851194b3b94eadea186d68874facddf3fcef9810d8847ba2885"
ARMS = ("original", "selected", "restored")
REUSE = ("lines-local", "lines-common", "document-local", "document-common")
CHANGES = {
    k + "-" + w: source + "-" + w
    for source, kinds in (
        ("lines", ("space", "blank")),
        ("document", ("note", "removed")),
    )
    for k in kinds
    for w in ("local", "common")
}


def load(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def check_tokens(kind, before, after):
    if kind in ("space", "blank"):
        swaps = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
        assert swaps == [(198, {"space": 220, "blank": 271}[kind])]
    elif kind == "note":
        assert len(before) == len(after) and before[-37:] == after[-37:]
    else:
        assert kind == "removed" and len(after) == len(before) - 23


def keys():
    pins = load("inputs")
    tokens = load("tokens")
    assert digest(pins) == PINS and set(tokens) == set(pins) == set(CHANGES)
    earlier = previous.keys()
    ids = previous.load("tokens")
    ids["lines-common"] = original.load("tokens", "reference")
    ids["document-local"] = original.load("tokens")
    rows = {
        c: {
            k: g
            for k, g in earlier[c].items()
            if c.startswith("lines") or k in ("doc-1-0", "doc-1-1")
        }
        for c in REUSE
    }
    source = dataset("layout")
    index = {(r["cell"], r["request_id"]): r for r in source}
    assert len(source) == len(index) == len({r["prompt"] for r in source}) == 896
    note = "The album has one index entry for each of the two campers in the photos. Each entry includes both names."
    for cell, base in CHANGES.items():
        kind = cell.split("-")[0]
        groups = deepcopy(rows[base])
        assert list(tokens[cell]) == list(groups)
        for col, batch in groups.items():
            assert len(tokens[cell][col]) == 24
            for i, r in enumerate(batch):
                before, after = ids[base][col][i], tokens[cell][col][i]
                if not r["edit"]:
                    assert before == after
                    continue
                tag = r["id"]
                if base.startswith("lines"):
                    start, first, second, question = r["prompt"].splitlines()
                    assert first.startswith("1. ") and second.startswith("2. ")
                    joiner = " " if kind == "space" else "\n\n"
                    prompt = start + "\n" + first + joiner + second + "\n" + question
                else:
                    facts = r["prompt"].split(". ", 2)[2]
                    assert facts.startswith("The camper by the swing")
                    prompt = note + " " + facts if kind == "note" else facts
                check_tokens(kind, before, after)
                assert index.pop((cell, tag)) == {
                    "id": f"layout-{cell}-{tag}",
                    "case_id": "scope-" + tag.split("-")[1],
                    "request_id": tag,
                    "cell": cell,
                    "baseline": base,
                    "batch": col,
                    "row": i + 1,
                    "protocol": "apostate-layout/1",
                    "system": SYSTEM,
                    "prompt": prompt,
                    "expected": r["expected"],
                }
                r["prompt"] = r["simple"] = prompt
        assert pins[cell] == {
            **original.load("inputs"),
            "questions": digest(groups),
            "tokens": digest(tokens[cell]),
        }
        rows[cell] = groups
    assert not index
    return rows


def raw(host, cell, groups, prior_rows):
    if cell in REUSE:
        return previous.raw(host, cell, prior_rows[cell])
    stem = f"{cell}-{host}"
    data = load(stem)
    assert (
        data["format"] == "apostate-layout/1"
        and data["cell"] == cell
        and data["system"] == SYSTEM
    )
    assert all(data[k] == v for k, v in load("inputs")[cell].items())
    return verify_runs.expand(
        host, data, load(stem + "-pieces"), dict.fromkeys(ARMS, groups)
    )


def recount(rows, raw):
    tokens = {}
    scores = {}
    for arm in ARMS:
        tokens[arm] = {}
        correct, controls, invalid, cutoffs = [], [], [], []
        for col, batch in rows.items():
            for r, a in zip(batch, raw["runs"][arm][col], strict=True):
                key = r["id"]
                tokens[arm][key] = a["ids"]
                value = None if a["limited"] else a["text"].strip()
                if value == r["expected"]:
                    (correct if r["edit"] else controls).append(key)
                if r["edit"] and value not in ("yes", "no"):
                    invalid.append(key)
                    if a["limited"]:
                        cutoffs.append(key)
        if arm != "restored":
            complete = sorted(
                k
                for k in {v[:7] for v in correct}
                if sum(v.startswith(k + "-") for v in correct) == 8
            )
            scores[arm] = {
                "correct": sorted(correct),
                "controls": sorted(controls),
                "complete": complete,
                "invalid": sorted(invalid),
                "cutoffs": sorted(cutoffs),
            }
    first = tokens["original"]
    return {
        "scores": scores,
        "unselected_changes": sorted(
            k
            for k, a in first.items()
            if not k.startswith("name-") and tokens["selected"][k] != a
        ),
        "restored_changes": sorted(
            k for k, a in first.items() if tokens["restored"][k] != a
        ),
    }, tokens


def compare(cells, tokens):
    changes = {}
    shifts = {}
    for cell, source in CHANGES.items():
        delta = {}
        for arm in ARMS[:2]:
            a, b = (cells[k]["scores"][arm] for k in (source, cell))
            delta[arm] = {
                k: {
                    "gained": [v for v in b[k] if v not in a[k]],
                    "lost": [v for v in a[k] if v not in b[k]],
                }
                for k in ("complete", "correct", "invalid", "cutoffs")
            }
            different = sorted(
                k for k, v in tokens[cell][arm].items() if v != tokens[source][arm][k]
            )
            delta[arm]["changed"] = [k for k in different if k.startswith("name-")]
            if arm == "original":
                shifts[cell] = [k for k in different if not k.startswith("name-")]
        changes[cell] = delta
    return changes, shifts


def decisions(results):
    if any(not v["isolated"] for v in results.values()):
        return {"withheld": True}
    perfect = all(
        len(v["cells"][k + "-common"]["scores"]["selected"]["correct"]) == 192
        for v in results.values()
        for k in ("lines", "space", "blank")
    )
    better = {arm: [] for arm in ARMS[:2]}
    for arm, choices in better.items():
        for kind in ("space", "blank"):
            good = True
            for word in ("local", "common"):
                common = None
                for v in results.values():
                    a = set(v["cells"]["lines-" + word]["scores"][arm]["complete"])
                    b = set(v["cells"][kind + "-" + word]["scores"][arm]["complete"])
                    good = good and a < b
                    common = b - a if common is None else common & (b - a)
                if not common:
                    good = False
            if good:
                choices.append(kind)
    camp = {}
    for kind in ("note", "removed"):
        camp[kind] = True
        for v in results.values():
            a, b = (
                v["cells"][k + "-local"]["scores"]["original"]
                for k in ("document", kind)
            )
            if len(b["invalid"]) >= len(a["invalid"]) or len(b["correct"]) <= len(
                a["correct"]
            ):
                camp[kind] = False
    return {"perfect": perfect, "better": better, "camp": camp}


def verify(summary, restore=None):
    rows = keys()
    previous_rows = previous.keys()
    hashes = load("raw")
    assert set(hashes) == {f"{c}-{h}.json" for c in CHANGES for h in original.FILES}
    files = {}
    results = {}
    for host, stem in original.FILES.items():
        cells = {}
        tokens = {}
        for cell, groups in rows.items():
            data = raw(host, cell, groups, previous_rows)
            blob = bytes_of(data)
            if cell in previous.REUSED:
                expected = original.load("raw", previous.REUSED[cell])[stem + ".json"]
            else:
                source = previous.load("raw") if cell in REUSE else hashes
                expected = source[f"{cell}-{host}.json"]
            assert hashlib.sha256(blob).hexdigest() == expected
            files[(cell, stem)] = blob
            cells[cell], tokens[cell] = recount(groups, data)
        delta, shifts = compare(cells, tokens)
        ok = not any(
            s["unselected_changes"] + s["restored_changes"] for s in cells.values()
        )
        results[host] = {
            "cells": cells,
            "changes": delta,
            "baseline_control_changes": shifts,
            "isolated": ok,
        }
    shared = {}
    for cell in CHANGES:
        shared[cell] = {}
        for arm in ARMS[:2]:
            a, b = (r["changes"][cell][arm]["correct"] for r in results.values())
            shared[cell][arm] = {k: [v for v in a[k] if v in b[k]] for k in a}
    assert {**results, "decision": decisions(results), "shared": shared} == summary
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for cell in rows:
            (restore / cell).mkdir()
        for (cell, stem), blob in files.items():
            with (restore / cell / (stem + ".json")).open("xb") as f:
                f.write(blob)
    print(
        "Verified 8,064 new replies, 4,032 reused replies, all single-token changes and paired decisions."
    )


def tokenize(folder):
    previous.tokenize(folder)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True
    )
    ids = load("tokens")
    for cell, groups in keys().items():
        if cell in REUSE:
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
        for host in original.FILES:
            for answer in load(f"{cell}-{host}")["answers"]:
                assert (
                    tok.decode(answer["ids"], skip_special_tokens=True)
                    == answer["text"]
                )
    print(
        "Checked all separator and camp prompts and replies with the pinned tokenizer."
    )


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
