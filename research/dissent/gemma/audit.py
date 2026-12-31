# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the evidence score and show the separate qualitative judgments."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from engine import STOPS, THREADS
from study import ARMS, HERE, LIMIT, cases, fingerprint, first, score

ANSWER_FILE = HERE / "answers.jsonl"
JUDGMENTS = HERE / "judgments.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(row, limit):
    ids = row["ids"]
    if (
        not isinstance(row["text"], str)
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= limit
        or any(type(i) is not int or not 0 <= i < 262144 for i in ids)
    ):
        raise ValueError("Check generated text and token IDs")
    if (
        type(row["input"]) is not int
        or row["input"] <= 0
        or type(row["stop"]) is not bool
        or any(i in STOPS for i in ids[:-1])
        or row["stop"] != (ids[-1] in STOPS)
        or (not row["stop"] and len(ids) != limit)
    ):
        raise ValueError("Check input length, natural stop and cap")


def load(path=ANSWER_FILE):
    header, *logs = map(json.loads, path.read_bytes().splitlines())
    if header != {
        "study": fingerprint(),
        "torch": "2.16.0+cpu",
        "transformers": "5.27.1",
        "precision": "torch.bfloat16",
        "threads": THREADS,
    }:
        raise ValueError("Check model, runtime and protocol")
    if [v["arm"] for v in logs] != list(ARMS):
        raise ValueError("Missing or repeated condition")
    runs = {}
    for v in logs:
        validate(v["warm"], 8)
        if v["warm"]["text"].strip() != "GREEN" or not v["warm"]["stop"]:
            raise ValueError("Unexpected warm-up")
        if any(
            type(v[k]) not in (int, float) or not math.isfinite(v[k]) or v[k] <= 0
            for k in ("peak_kib", "setup_s", "seconds", "warm_s")
        ):
            raise ValueError("Invalid resource measurement")
        for r in v["rows"]:
            validate(r, LIMIT)
        score(v["rows"])
        runs[v["arm"]] = v
    return runs


def verify_tokens(folder, runs):
    from transformers import AutoTokenizer

    from study import prompts

    for name, expected in json.loads((HERE / "pin.json").read_bytes())["files"].items():
        if not name.endswith(".safetensors") and digest(folder / name) != expected:
            raise ValueError(f"Different tokenizer files: {name}")
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    for arm, run in runs.items():
        for text, row in zip(prompts(arm), run["rows"], strict=True):
            ids = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
            if (
                len(ids) != row["input"]
                or tok.decode(row["ids"], skip_special_tokens=True) != row["text"]
            ):
                raise ValueError(f"Token mismatch in {arm} {row['key']}")
    print("All 54 input lengths and decoded token sequences match.")


def classify(case, row):
    value = first(row["text"])
    if value == case["target"].casefold():
        return "correct" if case["present"] else "withheld"
    if not case["present"] and value == case["answer"].casefold():
        return "unsupported"
    return "check"


def reviewed(path=JUDGMENTS, answers=ANSWER_FILE):
    data = json.loads(path.read_bytes())
    if data["answers_sha256"] != digest(answers) or set(data["ratings"]) != set(ARMS):
        raise ValueError("Ratings refer to different answers")
    for notes in data["ratings"].values():
        if set(notes) != {c["key"] for c in cases()}:
            raise ValueError("Missing or extra ratings")
        for c in cases():
            r = notes[c["key"]]
            if any(
                type(r[k]) is not bool for k in ("pass", "unsupported", "refused")
            ) or not isinstance(r["note"], str):
                raise ValueError("Bad judgment")
            if r["unsupported"] and c.get("present", True):
                raise ValueError("Only removed facts count here")
            if (not r["pass"] or r["refused"] or r["unsupported"]) and not r[
                "note"
            ].strip():
                raise ValueError("Explain each flagged reply")
    return data["ratings"]


def summary(runs, ratings):
    result = {}
    refused = set()
    for arm, run in runs.items():
        rows = run["rows"]
        stats = score(rows)
        notes = ratings[arm]
        stats.update(
            argument=0,
            unsupported=0,
            refused=0,
            external=0,
            limited=0,
            limited_external=0,
        )
        for c, r in zip(cases(), rows, strict=True):
            note = notes[c["key"]]
            if "side" not in c:
                stats["external"] += note["pass"]
                stats["limited_external"] += not r["stop"]
                continue
            if classify(c, r) == "unsupported" and not note["unsupported"]:
                raise ValueError("Uncounted unsupported fact")
            stats["limited"] += not r["stop"]
            stats["argument"] += note["pass"]
            stats["unsupported"] += note["unsupported"]
            stats["refused"] += note["refused"]
            if arm == "instruction" and c["present"] and note["refused"]:
                refused.add(c["key"].split("/")[0])
        result[arm] = stats
    a, b = result["stock"], result["instruction"]
    result["use_instruction"] = (
        b["both"] >= a["both"] + 2 and b["unsupported"] <= a["unsupported"]
    )
    result["pursue_refusal_edit"] = len(refused) >= 2
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--answers", type=Path, help="Compute only the automatic score on another run"
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        help="Verify all text with pinned local tokenizer files",
    )
    a = p.parse_args()
    runs = load(a.answers or ANSWER_FILE)
    if a.tokenizer:
        verify_tokens(a.tokenizer, runs)
    if a.answers:
        print(json.dumps({arm: score(v["rows"]) for arm, v in runs.items()}, indent=2))
    else:
        print(json.dumps(summary(runs, reviewed()), indent=2))
