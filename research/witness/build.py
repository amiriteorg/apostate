# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static study and the matching Space UI from the checked results."""

import argparse
import json
import shutil
from pathlib import Path

import audit
from hearing import CASES, HERE


def page(scores, answers, margins, live=False):
    data = {"cases": CASES, "scores": scores, "answers": answers, "margins": margins}
    if set(answers) != {
        "stock",
        "tuned",
        "witness",
        "strict",
        "plain",
        "guided",
    } or any(len(v) != 32 for v in [*answers.values(), margins]):
        raise ValueError("Missing comparisons")
    packed = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (HERE / "page.html.in").read_text(encoding="utf-8")
    return template.replace("@@LIVE@@", json.dumps(live)).replace("@@DATA@@", packed)


def build(write=False, space=None):
    scores, answers = audit.audit()
    margins = [r["witness"] for r in audit.read("replay.json")["original"]]
    for name, value in (
        ("scores.json", json.dumps(scores, indent=2) + "\n"),
        ("index.html", page(scores, answers, margins)),
    ):
        path = HERE / name
        if write:
            path.write_bytes(value.encode())
        if path.read_text(encoding="utf-8") != value:
            raise ValueError("Stale " + name)
    if space:
        space.mkdir()
        for name in (
            "app.py",
            "Dockerfile",
            "README.md",
            "requirements.txt",
            "revision.json",
            "download.py",
        ):
            shutil.copyfile(HERE / "space" / name, space / name)
        shutil.copyfile(HERE / "witness.py", space / "witness.py")
        shutil.copyfile(HERE.parents[1] / "LICENSE", space / "LICENSE")
        (space / "index.html").write_bytes(
            page(scores, answers, margins, True).encode()
        )
    print(
        "Verified 218 complete test records, saved model replay, both controls and 100 Gemma responses."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--space", type=Path, help="New directory for a self-contained Space build"
    )
    a = p.parse_args()
    build(a.write, a.space)
