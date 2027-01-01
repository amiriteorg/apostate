# SPDX-License-Identifier: AGPL-3.0-or-later
"""New ballots for the original Muse model. Freeze before testing the joint decoder."""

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


def outcomes(rows):
    assignments = reconcile.groups(rows)
    sets = {}
    for q, r in zip(ballots(), rows, strict=True):
        check(
            q["id"] == r["id"]
            and q["expected"] == r["expected"]
            and r["prompt_sha"] == p.digest(q["prompt"]),
            "Wrong confirmation input",
        )
        key, slot = q["id"].rsplit("/", 1)
        letters = assignments[key]["codes"]
        item = sets.setdefault(
            key.rsplit("/", 1)[0], {"reply": 0, "first": 0, "joint": 0}
        )
        item["reply"] += int(r["right"])
        item["first"] += int(r["first_right"])
        item["joint"] += int(bool(letters and letters[int(slot)] == q["expected"]))
    result = {}
    for name in ("reply", "first", "joint"):
        passed = [k for k, x in sets.items() if x[name] == 6]
        result[name] = {
            "right": sum(x[name] for x in sets.values()),
            "passed": passed,
            "both": [
                scene
                for scene in CASES
                if all(scene + "/" + key in passed for key in ("original", "reversed"))
            ],
        }
    result["ties"] = sum(x["codes"] is None for x in assignments.values())
    result["prediction"] = len(result["joint"]["both"]) >= 3 and len(
        result["joint"]["both"]
    ) > len(result["first"]["both"])
    return result


def collect(folder, out):
    import study_run as run
    import torch

    out.mkdir(exist_ok=True)
    dest = out / "reversal.json"
    check(not dest.exists(), "Already collected")
    model, tok = run.load("muse", folder)
    qs = list(ballots())
    inputs = run.c.unpad(run.encode("muse", tok, qs))
    import json

    check(
        json.loads((p.HERE / "reversal_inputs.json").read_bytes())
        == fingerprints(qs, inputs),
        "Changed confirmation panel",
    )
    print("Running", len(qs), "questions", flush=True)
    with torch.inference_mode():
        replies = list(run.generate("muse", "reversal", model, model, tok, qs))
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
    args = cli.parse_args()
    collect(args.folder, args.out)
