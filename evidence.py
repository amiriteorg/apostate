# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search local notes for evidence on both sides. One short passage per line."""

import argparse
import json
import math
from pathlib import Path

import checkpoints
from compute import Compute
from rerank import (
    EMBED,
    agreement,
    counterpart,
    hf_scores,
    logprob,
    pick,
    questions,
    reorder,
    search,
    shared_pick,
    shortlist,
    winners,
)
from retrieval import encoder_for

GOALS = ("For", "Against", "Inconclusive")


def check_matches(rows, numbers, threshold, *, shared=False):
    """Keep a model's first pick separate from the user's decision to trust it."""
    result = {}
    for i, goal in enumerate(GOALS[:2]):
        other = rows[counterpart(i)] if len(rows) == 6 else None
        if shared:
            if other is None:
                raise ValueError("--shared requires --opposite.")
            chosen, reason = shared_pick(rows[i], other, threshold)
        else:
            chosen, reason = pick(rows[i], threshold, other)
        result[goal] = {
            "line": numbers[chosen] if chosen is not None else None,
            "reason": reason,
            "top_share": math.exp(max(rows[i].values())),
        }
        if other is not None:
            result[goal]["opposite_top_share"] = math.exp(max(other.values()))
            if shared and chosen is not None:
                result[goal]["lower_share"] = math.exp(
                    min(rows[i][chosen], other[chosen])
                )
    return result


def find(
    claim,
    lines,
    encoder,
    model=None,
    device="cpu",
    opposite=None,
    *,
    check=None,
    shared=False,
    omit=(),
):
    """Keep the original order visible even if the second model disagrees."""
    claim = claim.strip()
    claims = [claim]
    if opposite is not None:
        if not opposite.strip() or opposite.strip() == claim:
            raise ValueError("Supply the opposite claim in your own words.")
        claims.append(opposite.strip())
    passages = {i: s.strip() for i, s in enumerate(lines, 1) if s.strip()}
    if shared:
        if not model or opposite is None:
            raise ValueError("--shared requires --opposite and --model.")
        if check is None:
            check = 0.5
    if check is not None and (not model or not 0 <= check <= 1):
        raise ValueError("--check requires --model and a label share from 0 to 1.")
    if any(n not in passages for n in omit):
        raise ValueError("--omit must refer to a nonempty line in the original file.")
    for n in set(omit):
        del passages[n]
    if not claim or not passages:
        raise ValueError("Provide a claim and at least one nonempty passage.")
    docs = list(passages.values())
    numbers = list(passages)
    if any(len(s) > 1200 for s in [*claims, *docs]):
        raise ValueError(
            "Use a short claim and passages of at most 1,200 characters each."
        )
    if model:
        config = Path(model) / "config.json"
        large = (
            config.is_file()
            and checkpoints.digest(config)
            == checkpoints.PINS["q14"]["files"]["config.json"]
        )
        checkpoints.verify(model, checkpoints.PINS["q14" if large else "q4"])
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
        model_rows = reorder(hits, pairs, [logprob(row) for row in logits])
        rankings["Qwen3 14B" if large else "Qwen3 4B"] = model_rows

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

    report = {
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
    if omit:
        report["omitted"] = sorted(set(omit))
    if check is not None:
        report["check"] = {
            "threshold": check,
            "results": check_matches(model_rows, numbers, check, shared=shared),
        }
        if shared:
            report["check"]["shared"] = True
    return report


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
    if "omitted" in report:
        print("Excluded lines  " + ", ".join(map(str, report["omitted"])))
    if "check" in report:
        check = report["check"]
        rule = f"Label share above {check['threshold']:.1%}"
        if check.get("shared"):
            rule += " both ways, using the best lower share on a shared line"
        elif len(report["claims"]) == 2:
            rule += " and the same top line both ways"
        print("\n" + rule)
        for goal, item in check["results"].items():
            result = (
                f"Line {item['line']}"
                if item["line"] is not None
                else f"No clear match ({item['reason']})"
            )
            if "lower_share" in item:
                result += f" (lower share {item['lower_share']:.1%})"
            print(f"{goal:<14}{result}")
        print("This check covers shortlisted passages only. All rankings follow.\n")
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
        "--model", type=Path, help="Also rerank with pinned Qwen3 4B Instruct or 14B"
    )
    parser.add_argument(
        "--check",
        type=float,
        metavar="SHARE",
        nargs="?",
        const=0.5,
        help="Require more than this share (default 0.5) and the same winner with --opposite unless --shared is set.",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="With --model and --opposite, pick the strongest shared line by its lower share. Implies --check 0.5 unless set.",
    )
    parser.add_argument(
        "--omit",
        type=int,
        metavar="LINE",
        action="append",
        default=[],
        help="Exclude a source line without changing the file. Repeat for more lines.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for the optional language model",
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
            args.claim,
            lines,
            args.encoder,
            args.model,
            args.device,
            args.opposite,
            check=args.check,
            shared=args.shared,
            omit=args.omit,
        )
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
