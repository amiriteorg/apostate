# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search local notes for evidence on both sides. One short passage per line."""

import argparse
import json
from pathlib import Path

import checkpoints
from compute import Compute
from rerank import (
    EMBED,
    agreement,
    counterpart,
    hf_scores,
    logprob,
    questions,
    reorder,
    search,
    shortlist,
    winners,
)
from retrieval import encoder_for

GOALS = ("For", "Against", "Inconclusive")


def find(claim, lines, encoder, model=None, device="cpu", opposite=None):
    """Keep the original order visible even if the second model disagrees."""
    claim = claim.strip()
    claims = [claim]
    if opposite is not None:
        if not opposite.strip() or opposite.strip() == claim:
            raise ValueError("Supply the opposite claim in your own words.")
        claims.append(opposite.strip())
    passages = {i: s.strip() for i, s in enumerate(lines, 1) if s.strip()}
    if not claim or not passages:
        raise ValueError("Provide a claim and at least one nonempty passage.")
    docs = list(passages.values())
    numbers = list(passages)
    if any(len(s) > 1200 for s in [*claims, *docs]):
        raise ValueError(
            "Use a short claim and passages of at most 1,200 characters each."
        )
    if model:
        checkpoints.verify(model, checkpoints.PINS["q4"])
    checkpoints.verify(encoder, checkpoints.PINS["embed"])
    cosine = search(encoder_for(encoder, EMBED), claims, docs)
    hits, pairs = shortlist(claims, docs, cosine)
    rankings = {
        "Embedding": [
            {j: row[j] for j in ids} for ids, row in zip(hits, cosine, strict=True)
        ]
    }
    if model:
        logits, _ = hf_scores(
            model, questions(claims, docs, pairs), Compute(device, "bfloat16", 1, 8)
        )
        rankings["Qwen3 4B"] = reorder(hits, pairs, [logprob(row) for row in logits])

    def order(row):
        return {
            "lines": [
                numbers[j] for j in sorted(row, key=lambda j: (-row[j], docs[j]))
            ],
            "tied_first": len(winners(row)) > 1,
        }

    def compare(rows, i):
        first = {"claim": order(rows[i])}
        if opposite is not None:
            second = rows[counterpart(i)]
            first.update(opposite=order(second), first_match=agreement(rows[i], second))
        return first

    return {
        "claims": claims,
        "searched": len(docs),
        "passages": [
            {"line": numbers[j], "text": docs[j]} for j in sorted({j for _, j in pairs})
        ],
        "rankings": {
            name: {goal: compare(rows, i) for i, goal in enumerate(GOALS)}
            for name, rows in rankings.items()
        },
    }


def display(report):
    def printable(text):
        return "".join(c if c.isprintable() else " " for c in text)

    def order(item):
        return " ".join(map(str, item["lines"])) + (
            " (tie)" if item["tied_first"] else ""
        )

    print(printable(report["claims"][0]))
    if len(report["claims"]) == 2:
        print("Opposite claim  " + printable(report["claims"][1]))
    print(
        f"Searched {report['searched']} passages. Best matches first, by line number."
    )
    for name, goals in report["rankings"].items():
        print("\n" + name)
        for i, (goal, item) in enumerate(goals.items()):
            text = f"{goal:<14}" + order(item["claim"])
            if "opposite" in item:
                other = GOALS[counterpart(i) % 3].lower()
                text += (
                    f"  |  {other} (opposite)  "
                    + order(item["opposite"])
                    + "  |  "
                    + item["first_match"]
                    + " first"
                )
            print(text)
    print(
        "\nThese are search results. A passage can rank first even if no passage proves the claim."
    )
    for p in report["passages"]:
        print(f"\n[{p['line']}] {printable(p['text'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", type=Path, help="UTF-8 text file")
    parser.add_argument("claim")
    parser.add_argument(
        "--opposite",
        help="Check the same evidence with a logically opposite claim that you supply",
    )
    parser.add_argument(
        "--encoder",
        type=Path,
        default=Path("sessions/embedding"),
        help="Pinned Qwen3 Embedding 0.6B folder (default sessions/embedding)",
    )
    parser.add_argument(
        "--model", type=Path, help="Also rerank with a local Qwen3 4B Instruct folder"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for the optional 4B model",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print a machine-readable report"
    )
    args = parser.parse_args()
    if args.device == "cuda" and not args.model:
        parser.error("--device cuda requires --model")
    try:
        lines = args.notes.read_text(encoding="utf-8-sig").splitlines()
        result = find(
            args.claim, lines, args.encoder, args.model, args.device, args.opposite
        )
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
