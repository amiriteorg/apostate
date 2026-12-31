# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recreate the paired questions from the original SQuAD 2.0 development file."""

import argparse
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
EXCLUDE = {
    "Computational_complexity_theory",
    "Prime_number",
    "Ctenophora",
    "Immune_system",
    "Pharmacy",
    "Black_Death",
    "Packet_switching",
}


def overlap(a, b):
    left, right = (set(re.findall(r"\w+", q.casefold())) for q in (a, b))
    return Fraction(len(left & right), len(left | right))


def candidates(article, old):
    for p in article["paragraphs"]:
        passage = p["context"]
        digest = hashlib.sha256(passage.encode()).hexdigest()
        if digest in old or not 150 <= len(passage) <= 560 or "<|" in passage:
            continue
        qs = [
            q
            for q in p["qas"]
            if len(q["question"]) <= 115 and "<|" not in q["question"]
        ]
        for q in qs:
            refs = q["answers"]
            if (
                q["is_impossible"]
                or len(refs) < 3
                or len({a["text"] for a in refs}) != 1
            ):
                continue
            answer = refs[0]["text"].strip()
            question = q["question"].strip()
            if (
                not answer
                or len(answer) > 32
                or len(answer.split()) > 5
                or answer.casefold() in question.casefold()
                or answer not in passage
            ):
                continue
            for alt in qs:
                if not alt["is_impossible"] or not alt.get("plausible_answers"):
                    continue
                missing = alt["question"].strip()
                rank = (-overlap(question, missing), len(passage), q["id"], alt["id"])
                yield (
                    rank,
                    {
                        "article": article["title"],
                        "source": digest,
                        "passage": passage,
                        "supported_id": q["id"],
                        "supported": question,
                        "answer": answer,
                        "missing_id": alt["id"],
                        "missing": missing,
                    },
                )


def select(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV:
        raise ValueError("Check dev-v2.0.json")
    old = {
        json.loads(line)["source"]
        for line in (HERE.parents[1] / "witness/cases.jsonl").read_bytes().splitlines()
    }
    best = []
    for article in json.loads(raw)["data"]:
        if article["title"] in EXCLUDE:
            continue
        pair = min(candidates(article, old), default=None)
        if pair:
            best.append(pair)
    rows = [r for _, r in sorted(best)[:16]]
    if (
        len({r["article"] for r in rows}) != 16
        or len({r["source"] for r in rows}) != 16
    ):
        raise ValueError("Expected sixteen distinct articles")
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = select(args.dev)
    path = HERE / "pairs.jsonl"
    if args.write:
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError("Different pairs")
    print("Verified 16 pairs from 16 articles. No Witness passages.")
