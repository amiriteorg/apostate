# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit every top match, source removal, threshold and paired change offline."""

import hashlib
import json
import math
from pathlib import Path

from records import digest, records

HERE = Path(__file__).resolve().parent
METHODS = ("full", "prefix", "embed")


def summary(rows, t, n):
    if (
        set(rows) != {"hit", "score", "other", "missing_score"}
        or any(len(v) != 2 * n for v in rows.values())
        or not math.isfinite(t)
    ):
        raise ValueError("Invalid retrieval record.")
    counts = {k: [] for k in ("top", "correct", "declined", "both")}
    for i, (hit, score, other, missing) in enumerate(
        zip(*(rows[k] for k in ("hit", "score", "other", "missing_score")), strict=True)
    ):
        gold = i % n
        if not (
            type(hit) is type(other) is int
            and 0 <= hit < n
            and 0 <= other < n
            and -1.00001 <= missing <= score <= 1.00001
            and other != gold
            and (hit == gold or (hit == other and score == missing))
        ):
            raise ValueError("Invalid rank after removal.")
        if hit == gold:
            counts["top"].append(i)
            if score >= t:
                counts["correct"].append(i)
                if missing < t:
                    counts["both"].append(i)
        if missing < t:
            counts["declined"].append(i)
    return {
        **counts,
        "en": sum(i < n for i in counts["top"]),
        "zh": sum(i >= n for i in counts["top"]),
    }


def audit(train, data):
    if any(train[k] != digest(records(k)) for k in ("train", "dev")) or data[
        "test"
    ] != digest(records("test")):
        raise ValueError("Catalog changed.")
    if data["encoder"] != train["encoder"] or set(data["runs"]) != set(METHODS):
        raise ValueError("Check encoder and baselines.")
    scores = {}
    for k in METHODS:
        dev = train["calibration"][k]
        values = dev["score"] + dev["missing_score"] + [2.0]
        _, t = max(
            (len(summary(dev, v, len(records("dev")))["both"]), v) for v in set(values)
        )
        if train["thresholds"][k] != t:
            raise ValueError("Calibration changed.")
        scores[k] = summary(data["runs"][k], t, len(records("test")))
    after = set(scores["embed"]["both"])
    full = scores["full"]
    before = set(full["both"])
    passed = len(after) > max(len(before), len(scores["prefix"]["both"])) and all(
        scores["embed"][k] >= full[k] for k in ("en", "zh")
    )
    return {
        "scores": scores,
        "gained": sorted(after - before),
        "lost": sorted(before - after),
        "passed": passed,
    }


def load(folder=HERE):
    files = {"training.json", "results.json", "embedding.json", "embed-128.safetensors"}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        if (
            name not in files
            or hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha
        ):
            raise ValueError("Unexpected artifact or hash.")
        files.remove(name)
    if files:
        raise ValueError("Incomplete manifest.")
    train, data = [
        json.loads((folder / n).read_bytes()) for n in ("training.json", "results.json")
    ]
    if train["encoder"] != json.loads((folder / "embedding.json").read_bytes())[
        "revision"
    ] or data["summary"] != audit(train, data):
        raise ValueError("Check scores or encoder.")
    return train, data


if __name__ == "__main__":
    train, data = load()
    for k, s in data["summary"]["scores"].items():
        print(
            k,
            "EN/zh top",
            s["en"],
            s["zh"],
            "correct",
            len(s["correct"]),
            "declined",
            len(s["declined"]),
            "both",
            len(s["both"]),
        )
    print(
        "Gained",
        len(data["summary"]["gained"]),
        "lost",
        len(data["summary"]["lost"]),
        "passed",
        data["summary"]["passed"],
    )

    from embed import cutoff

    for k in METHODS:
        for i, lang in enumerate(("en", "zh")):
            t = cutoff(train, lang, k)
            paired = summary(data["runs"][k], t, len(records("test")))["both"]
            print(
                "Exploratory",
                k,
                lang,
                t,
                sum(j // len(records("test")) == i for j in paired),
            )
