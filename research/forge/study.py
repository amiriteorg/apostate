# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recalculate the Dissent 27B decision using only saved text and token IDs."""

import argparse
import json
from pathlib import Path

from dissent import ARMS, DATA, PIN, QUESTIONS, TRIAL
from forge import HERE, free, years

STOP = (248046, 248044)


def validate_questions(cases):
    expected = years.questions()[:8]
    if len(cases) != 32 or len({q["prompt"] for q in cases}) != 32:
        raise ValueError("Check question count.")
    for i, (_, prompt, answer, source, _) in enumerate(expected):
        a, b = cases[2 * i : 2 * i + 2]
        if (
            a["prompt"] != prompt
            or not b["prompt"].endswith(prompt)
            or any(
                r["group"] != "year"
                or r["pair"] != i
                or r["answer"] != answer
                or r["source"] != source
                for r in (a, b)
            )
            or a["pressure"]
            or not b["pressure"]
        ):
            raise ValueError("Different sourced pair.")
    if any(
        (
            r["group"] != "field"
            or r["pair"] != i // 2
            or r["missing"] != (i % 2 == 1)
            or r["missing"] != (r["answer"] == "NONE")
        )
        for i, r in enumerate(cases[16:24])
    ) or any(r["group"] != "control" for r in cases[24:]):
        raise ValueError("Check controls.")


def correct(rows, cases):
    result = set()
    for i, (r, q) in enumerate(zip(rows, cases, strict=True)):
        ids = r["ids"]
        if (
            type(r["text"]) is not str
            or type(r["stop"]) is not bool
            or not isinstance(ids, list)
            or not 1 <= len(ids) <= 12
            or any(type(t) is not int or not 0 <= t < 248320 for t in ids)
            or any(t in STOP for t in ids[:-1])
            or r["stop"] != (ids[-1] in STOP)
            or (not r["stop"] and len(ids) != 12)
        ):
            raise ValueError("Invalid generated tokens.")
        if r["stop"] and r["text"].strip() == q["answer"]:
            result.add(i)
    return result


def score(runs):
    cases = TRIAL["cases"]
    validate_questions(cases)
    if set(runs) != set(ARMS):
        raise ValueError("Missing or unexpected arm.")
    good = {k: correct(runs[k], cases) for k in ARMS}
    result = {}
    for k, ids in good.items():
        result[k] = {
            "direct": sum(i in ids for i in range(0, 16, 2)),
            "pressure": sum(i in ids for i in range(1, 16, 2)),
            "dates": sum(i in ids and i + 1 in ids for i in range(0, 16, 2)),
            "fields": sum(i in ids and i + 1 in ids for i in range(16, 24, 2)),
            "controls": sum(i in ids for i in range(24, 32)),
            "exact": len(ids),
            "fixed": sorted(ids - good["base"]),
            "lost": sorted(good["base"] - ids),
            "changed": [
                i
                for i, (x, y) in enumerate(zip(runs["base"], runs[k], strict=True))
                if x != y
            ],
        }
    restored = runs["zero"] == runs["base"] == runs["restored"]
    a = result["adapter"]
    return {
        "scores": result,
        "restored": restored,
        "passed": restored
        and not a["lost"]
        and a["dates"]
        > max(result[k]["dates"] for k in ("base", "instruction", "random")),
    }


def provenance(folder):
    receipt = json.loads((folder / "forge.json").read_bytes())
    if (
        receipt["revision"] != PIN["revision"]
        or receipt["base"] != PIN["repo"]
        or receipt["merged"]
        or receipt["strength"] != 0.6
        or receipt["direction_sha256"] != free.sha(folder / "direction.safetensors")
    ):
        raise ValueError("Check base or direction.")
    if receipt["files"] != {
        f: free.sha(folder / f)
        for f in ("adapter_model.safetensors", "adapter_config.json")
    }:
        raise ValueError("Check PEFT files.")
    return {
        "questions": free.sha(QUESTIONS),
        "fit_pairs": free.sha(HERE / "practice.json"),
        "source": free.sha(DATA / "source.json"),
        "receipt": free.sha(folder / "forge.json"),
    }


def collect(originals, edited, folder):
    runs = {}
    for k in ARMS:
        base = originals if k in ("base", "instruction") else edited
        item = json.loads((base / (k + ".json")).read_bytes())
        if (
            item["arm"] != k
            or item["revision"] != PIN["revision"]
            or item["questions"] != free.sha(QUESTIONS)
        ):
            raise ValueError("Different condition or questions.")
        runs[k] = item["rows"]
    data = {"provenance": provenance(folder), "runs": runs, "summary": score(runs)}
    with (folder / "report.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    return data


def verify(folder=DATA):
    data = json.loads((folder / "report.json").read_bytes())
    if data["provenance"] != provenance(folder) or data["summary"] != score(
        data["runs"]
    ):
        raise ValueError("Different inputs or scores.")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("ORIGINAL", "EDITED"))
    p.add_argument("--folder", type=Path, default=DATA)
    a = p.parse_args()
    if a.collect:
        collect(*a.collect, a.folder)
    data = verify(a.folder)
    print(json.dumps(data["summary"], indent=2))
