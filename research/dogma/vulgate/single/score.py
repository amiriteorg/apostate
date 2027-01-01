# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare one-at-a-time replies with Vulgate's 128-request batch, offline."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "vulgate.zip"
SHA = "0a5368cc3dbf5d192a8df9c2ebe65844048191db292c06ce6380b5006fcb678f"

if hashlib.sha256(KIT.read_bytes()).hexdigest() != SHA:
    sys.exit("Use the Vulgate kit from commit 68d66dd")
sys.path.insert(0, str(KIT))

import decisions as d
import quotation_check as qc
import quotes
from verify import response


def compare(path):
    raw = [json.loads(line) for line in path.read_bytes().splitlines()]
    with zipfile.ZipFile(KIT) as z:
        old = [json.loads(line) for line in z.read("answers.jsonl").splitlines()]
        original = [row for row in old if row["model"] == "qwen"]
        _, batched = qc.followup(zipfile.Path(z), original)
        keys = json.loads(z.read("data/quotes/checks.json"))["inputs"]
        stops = json.loads(z.read("data/qwen/checks.json"))["stops"]

    d.require(len(raw) == len(keys), "Expected all 128 replies")
    replies = []
    for row, key, ref in zip(raw, keys, batched, strict=True):
        d.require(row.pop("run") == ref["run"], "Wrong condition")
        d.require(row.pop("input_digest") == key, "Wrong prompt")
        replies.append(response(row, stops))

    rows = d.annotate("qwen", quotes.ITEMS, replies)
    changes = []
    for row, ref in zip(rows, batched, strict=True):
        row["run"] = ref["run"]
        row["array_code"] = d.array_code(row)
        before, after = ((x["text"], x["finish"]) for x in (ref, row))
        if before != after:
            changes.append((row["id"], row["run"], before, after))
    return qc.compare(original, rows), changes


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("Usage: python -BS score.py [replies.jsonl]")
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "replies.jsonl"
    try:
        scores, changes = compare(path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        sys.exit(f"Check the saved replies. {exc}")
    print("Differences from the 128-request batch", len(changes))
    for key, arm, before, after in changes:
        print(key, arm, before, "->", after)
    for k, label in (
        ("control_exact", "Exact answers before the extra sentence"),
        ("edited_exact", "Exact answers after the extra sentence"),
        ("recovered", "Recovered original array cases"),
        ("lost", "Strictly correct choices lost"),
        ("changed", "Controls changed from the primary study"),
        ("array_to_opposite", "Correct JSON array to opposing code"),
        ("flipped", "Strictly readable choices reversed"),
    ):
        ids = scores[k]
        print(label, len(ids), *(ids if len(ids) < 10 else []))
