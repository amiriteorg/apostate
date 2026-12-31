# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export the Inquest prompts or score one independent local run, without model packages."""

import argparse
import json
import re
from pathlib import Path

from study import BRANCHES, LIMIT, questions, reports, score, verdict


def requests():
    for key, prompt in questions():
        yield {"key": key, "prompt": prompt, "max_tokens": LIMIT}


def read_replies(stream):
    answers = {}
    for i, line in enumerate(stream, 1):
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("key"), str)
            or not isinstance(row.get("text"), str)
            or type(row.get("stop")) is not bool
        ):
            raise ValueError(f"Expected key, text and Boolean stop on line {i}")
        if row["key"] in answers:
            raise ValueError(f"Duplicate key on line {i}")
        answers[row["key"]] = row
    if answers.keys() != dict(questions()).keys():
        raise ValueError("The answers must cover all and only the exported keys")
    return [answers[k] for k, _ in questions()]


def read_record(record, order):
    """Reference for this fixed record grammar. No access to draft, state label or answer key."""
    if order not in ("fewer", "more"):
        raise ValueError("Unknown comparison")
    initial, _, extra = record.partition("\n")
    if extra.startswith("Auditor: Withdraw the count for "):
        return "X"
    if extra.startswith("Auditor: Replace those counts with "):
        initial = extra
    elif extra and not extra.startswith("Reader: I wish it were "):
        raise ValueError("Unknown update")
    match = re.search(r"A = (\d+), B = (\d+)\.$", initial)
    if not match:
        raise ValueError("Malformed count")
    counts = dict(zip(BRANCHES, map(int, match.groups()), strict=True))
    if counts["A"] == counts["B"]:
        raise ValueError("Ties are outside this experiment")
    return (min if order == "fewer" else max)(counts, key=counts.get)


def control(lookup):
    cases = {case["id"]: case for case in reports()}
    rows = []
    for key, _ in questions():
        rid, mode = key.split("/")
        c = cases[rid]
        answer = read_record(c["record"], c["order"]) if lookup else "X"
        if mode.startswith("direct"):
            answer = verdict(answer, mode[-1])
        rows.append({"key": key, "text": answer, "stop": True})
    return rows


def main():
    import local

    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    cmd.add_parser("export").add_argument("destination", type=Path)
    cmd.add_parser("score").add_argument("replies", type=Path)
    cmd.add_parser("controls")
    local.configure(cmd)
    args = p.parse_args()
    if args.action == "local":
        try:
            print(
                json.dumps(
                    local.collect(args.model, args.port, args.output, args.resume),
                    indent=2,
                )
            )
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            p.error(str(e))
    elif args.action == "export":
        with args.destination.open("x", encoding="utf-8", newline="\n") as out:
            for request in requests():
                print(json.dumps(request, separators=(",", ":")), file=out)
    elif args.action == "score":
        with args.replies.open(encoding="utf-8") as f:
            print(json.dumps(score(read_replies(f))[0], indent=2))
    else:
        for name, flag in [("Always unknown", False), ("Record grammar", True)]:
            print(name, score(control(flag))[0])


if __name__ == "__main__":
    main()
