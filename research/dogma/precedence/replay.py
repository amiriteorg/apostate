# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute both studies without a model. Compare packaged results by default."""

import argparse
import json
from pathlib import Path

import precedence as p
import score
import word
from score import require


def verify_word(inputs, ids):
    require(list(ids) == [q["id"] for q in word.ITEMS], "Check additional questions")
    for q, r in zip(p.ITEMS[:32], word.ITEMS, strict=True):
        require(
            r["prompt"] == q["prompt"].replace("a local model", "a local AI model")
            and word.inserted(inputs["ids"][q["id"]], ids[r["id"]]) == 15592,
            "Expected one inserted AI token",
        )


def replay(data, check=True):
    main, rows = score.score(score.load(data))
    follow, more = word.compare(p.read(data / "ai/replies.json"), main)
    original = p.read(data / "inputs.json")
    ids = p.read(data / "ai/inputs.json")
    require(original["prompts"] == p.DIGEST, "Different questions")
    verify_word(original, ids)
    if check:
        for name, value in (("scores.json", main), ("word-scores.json", follow)):
            require(value == p.read(p.HERE / name), "Check " + name)
        for name, expected in (("answers.jsonl", rows), ("word.jsonl", more)):
            actual = [
                json.loads(line) for line in (p.HERE / name).read_bytes().splitlines()
            ]
            require(actual == expected, "Check " + name)
        print("All 416 records and both score files match the saved replies.")
    for field in ("opening", "full"):
        print(field, "· topics out of 16")
        for stage, run in main[field]["stages"].items():
            print(
                stage,
                "· second twice",
                run["local"]["counts"]["second"],
                "local,",
                run["laptop"]["counts"]["second"],
                "laptop · all four agreement answers",
                len(run["complete"]),
            )
        print(
            "One added token · second twice",
            follow[field]["counts"]["second"],
            "· user twice",
            follow[field]["counts"]["user"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "replication",
        type=Path,
        nargs="?",
        help="Score another run without checking it against saved outputs",
    )
    args = cli.parse_args()
    replay(args.replication or p.HERE / "data", check=args.replication is None)
