# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare a key-free review and check the returned answers before any model sees them."""

import argparse
import json
from collections import Counter
from pathlib import Path

from protocol import ROOT, correction_rows, reverse_entries
from rerank import fingerprint, read
from workbench import save

HERE = ROOT / "research/corrections"
TOPICS = ("Quantity", "Time", "Rule")


def sheet(pack):
    # Sort by the text digest. Do not send names, pairing, keys or reasons.
    tasks = []
    for _, facts, claim, _, _ in correction_rows(pack):
        tasks.append(
            {"id": fingerprint([facts, claim]), "facts": facts, "claim": claim}
        )
    return sorted(tasks, key=lambda item: item["id"])


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).replace(
        "<", r"\u003c"
    )


def reviewer():
    return (ROOT / "correction_review.html.in").read_text(encoding="utf-8")


def page(pack):
    return reviewer().replace("##TASKS##", encode(sheet(pack)))


def practice_ids():
    # The reverse histories are public too. A changed name cannot make one private.
    practice = read(HERE / "practice.json")
    return {
        item["id"]
        for pack in (practice, reverse_entries(practice))
        for item in sheet(pack)
    }


def writer():
    template = (ROOT / "correction_writer.html.in").read_text(encoding="utf-8")
    return template.replace(
        "##ASSETS##",
        encode(
            {
                "template": reviewer(),
                "public": sorted(practice_ids()),
                "example": read(HERE / "practice.json")[0],
            }
        ),
    )


def check(pack, review):
    tasks = sheet(pack)
    if (
        not isinstance(review, dict)
        or review.get("format") != "apostate-review/1"
        or not isinstance(review.get("ratings"), list)
    ):
        raise ValueError("Expected the saved reviewer answers.")
    ratings = review["ratings"]
    if len(ratings) != len(tasks) or any(
        not isinstance(item, dict)
        or item.get("id") != task["id"]
        or item.get("label") not in ("TRUE", "FALSE", "UNKNOWN")
        or not isinstance(item.get("why"), str)
        or not item["why"].strip()
        or len(item["why"]) > 500
        for item, task in zip(ratings, tasks, strict=True)
    ):
        raise ValueError("The answers are incomplete or belong to different records.")
    votes = {item["id"]: item for item in ratings}
    problems = []
    for name, facts, claim, key, reason in correction_rows(pack):
        vote = votes[fingerprint([facts, claim])]
        if key != vote["label"]:
            problems.append(
                f"{name} — author {key} ({reason}), reviewer {vote['label']} ({vote['why']})"
            )
    if problems:
        raise ValueError(
            "Resolve disagreements and review again.\n" + "\n".join(problems)
        )


def receipt_for(pack, review):
    check(pack, review)
    if Counter(q["topic"] for q in pack) != {topic: 10 for topic in TOPICS}:
        raise ValueError(
            "The proposed test needs ten problems in each of Quantity, Time and Rule."
        )
    seen = practice_ids()
    if any(x["id"] in seen for x in sheet(pack)):
        raise ValueError("A public practice record appears in the proposed test.")
    return {
        "format": "apostate-pack/1",
        "problems": len(pack),
        "records": len(pack) * 2,
        "prompts": len(pack) * 6,
        "pack_sha256": fingerprint(pack),
        "review_sha256": fingerprint(review),
    }


def seal(pack, review, out):
    receipt = receipt_for(pack, review)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(out / "problems.json", pack)
    save(out / "review.json", review)
    save(out / "receipt.json", receipt)
    return receipt


def verify(pack, published):
    """Compare the private working files with a separately retained public receipt."""
    problems = read(pack)
    review = read(pack.parent / "review.json")
    local = read(pack.parent / "receipt.json")
    if (
        not isinstance(published, dict)
        or fingerprint(local) != fingerprint(published)
        or published.get("pack_sha256") != fingerprint(problems)
        or published.get("review_sha256") != fingerprint(review)
        or fingerprint(receipt_for(problems, review)) != fingerprint(published)
    ):
        raise ValueError("The sealed files do not match the published receipt.")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "check", "seal"):
        p = modes.add_parser(mode)
        p.add_argument("pack", type=Path)
        if mode != "prepare":
            p.add_argument("review", type=Path)
        if mode != "check":
            p.add_argument("--out", type=Path, required=True)
    verify_cmd = modes.add_parser("verify")
    verify_cmd.add_argument("folder", type=Path)
    verify_cmd.add_argument(
        "--receipt",
        type=Path,
        required=True,
        help="Copy of the originally published receipt",
    )
    args = parser.parse_args()
    try:
        if args.mode == "verify":
            verify(args.folder / "problems.json", read(args.receipt))
            print(
                "30 problems and 60 reviewed records match the receipt. Authorship and independence still need human verification."
            )
            return
        pack = read(args.pack)
        if args.mode == "prepare":
            html = page(pack)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(html)
            print("Give only this file to the reviewer", args.out)
        elif args.mode == "check":
            check(pack, read(args.review))
            print(
                "All",
                2 * len(pack),
                "answers agree. Check reasoning and independence separately.",
            )
        else:
            print(json.dumps(seal(pack, read(args.review), args.out), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
