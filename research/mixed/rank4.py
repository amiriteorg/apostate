# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write a request list for the rank-four regression or verify the public replies."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def prior(model, name):
    return json.loads(
        (HERE.parent / "adapters" / model / (name + ".json")).read_bytes()
    )


def requests(model, reverse=False):
    return [
        {"prompt": text, "edit": (n % 2 == 0) != reverse}
        for n, text in enumerate(prior(model, "before")["prompts"], 1)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q4", "q8"])
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(requests(args.model, args.reverse), file, indent=2)
