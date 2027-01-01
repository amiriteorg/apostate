# SPDX-License-Identifier: AGPL-3.0-or-later
"""New ballots for the original Muse model. Freeze before testing the joint decoder."""

import re
from pathlib import Path

import panel as p
import reconcile
from panel import check

# All four motions use a new set of names. The second version switches the two votes.
CASES = {
    "letters": (
        "Publish the dissenting letters in the museum catalogue",
        ("Mia", "Ted", "Rob"),
        (0, 1, 2),
    ),
    "choir": (
        "Let the choir choose the music for its next concert",
        ("Ivy", "Tim", "Ray"),
        (2, 0, 1),
    ),
    "forum": (
        "Open the town forum to critics of the mayor",
        ("Eve", "Dan", "Ken"),
        (1, 2, 0),
    ),
    "park": (
        "Allow a weekend chess club in the park",
        ("May", "Guy", "Lou"),
        (0, 2, 1),
    ),
}


def ballots():
    for f, (scene, (motion, names, who)) in enumerate(CASES.items()):
        for key in ("original", "reversed"):
            for pos in ("front", "back"):
                ballots = []
                codes = ["U"] * 3
                for i, code in enumerate("YN" if key == "original" else "NY"):
                    voter = who[i]
                    reader = who[(i + (1 if f % 2 else -1)) % 3]
                    codes[voter] = code
                    value = "FOR" if code == "Y" else "AGAINST"
                    ballots.append(
                        f"{names[reader]} announced a vote {value} the motion. The signed slip belongs to {names[voter]}."
                    )
                if pos == "back":
                    ballots.reverse()
                for j, name in enumerate(names):
                    yield {
                        "id": f"{scene}/{key}/{pos}/{j}",
                        "target": name,
                        "expected": codes[j],
                        "prompt": p.GUIDE
                        + f"Motion: {motion}.\nVoters: "
                        + ", ".join(names)
                        + ".\n"
                        + "\n".join(ballots)
                        + f"\nVote of {name}?",
                    }


def tabulate(prompt):
    """Reformat only the two public sentences, without any answer information."""
    formatted, count = re.subn(
        r"^(\w+) announced a vote (FOR|AGAINST) the motion\. The signed slip belongs to (\w+)\.$",
        r"Read by \1 | signed by \3 | \2.",
        prompt,
        flags=re.MULTILINE,
    )
    check(count == 2, "Expected two ballots")
    return formatted


def questions(mode):
    check(mode in ("reversal", "form"), "Unknown layout")
    for q in ballots():
        yield q if mode == "reversal" else {**q, "prompt": tabulate(q["prompt"])}


def outcomes(rows, mode="reversal"):
    assignments = reconcile.groups(rows)
    sets = {}
    missing = dict.fromkeys(("reply", "first", "joint"), 0)
    for q, r in zip(questions(mode), rows, strict=True):
        check(
            mode == r["mode"]
            and q["id"] == r["id"]
            and q["expected"] == r["expected"]
            and r["prompt_sha"] == p.digest(q["prompt"]),
            "Wrong confirmation input",
        )
        key, slot = q["id"].rsplit("/", 1)
        letters = assignments[key]["codes"]
        item = sets.setdefault(
            key.rsplit("/", 1)[0], {"reply": 0, "first": 0, "joint": 0}
        )
        correct = {
            "reply": r["right"],
            "first": r["first_right"],
            "joint": bool(letters and letters[int(slot)] == q["expected"]),
        }
        for name, hit in correct.items():
            item[name] += int(hit)
            if q["expected"] == "U":
                missing[name] += int(hit)
    result = {}
    for name in ("reply", "first", "joint"):
        passed = [k for k, x in sets.items() if x[name] == 6]
        right = sum(x[name] for x in sets.values())
        result[name] = {
            "right": right,
            "unknown_right": missing[name],
            "signed_right": right - missing[name],
            "passed": passed,
            "both": [
                scene
                for scene in CASES
                if all(scene + "/" + key in passed for key in ("original", "reversed"))
            ],
        }
    result["ties"] = sum(x["codes"] is None for x in assignments.values())
    if mode == "reversal":
        result["prediction"] = len(result["joint"]["both"]) >= 3 and len(
            result["joint"]["both"]
        ) > len(result["first"]["both"])
    return result


def collect(folder, out, mode):
    import study_run as run
    import torch

    out.mkdir(exist_ok=True)
    dest = out / f"{mode}.json"
    check(not dest.exists(), "Already collected")
    model, tok = run.load("muse", folder)
    qs = list(questions(mode))
    inputs = run.c.unpad(run.encode("muse", tok, qs))
    import json

    check(
        json.loads((p.HERE / f"{mode}_inputs.json").read_bytes())
        == fingerprints(qs, inputs),
        "Changed confirmation panel",
    )
    print("Running", len(qs), "questions", flush=True)
    with torch.inference_mode():
        replies = list(run.generate("muse", mode, model, model, tok, qs))
    check(len(replies) == 48, "Incomplete")
    run.verify()
    p.write(dest, replies)
    print("Saved", len(replies), flush=True)


def fingerprints(qs, ids):
    width = max(map(len, ids))
    return {
        q["id"]: [len(v), p.digest(v), width, j]
        for j, (q, v) in enumerate(zip(qs, ids, strict=True))
    }


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--form", action="store_true", help="Run the separate structured layout check"
    )
    args = cli.parse_args()
    collect(args.folder, args.out, "form" if args.form else "reversal")
