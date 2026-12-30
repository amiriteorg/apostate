# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try two equal-length answer formats on unedited SmolLM2."""

import argparse
import sys
from pathlib import Path

import adapter
import order_study as study
import resolve_study
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = study.HERE / "case"
FORMAT = "apostate-order-case/1"
LIMIT = study.LIMIT
FORMS = {"title": ("Yes", "No"), "lower": ("yes", "no")}


def groups():
    binary = {**study.groups(), **study.checks()}
    del binary["copy"]
    out = {}
    for form, (yes, no) in FORMS.items():
        for key, group in binary.items():
            out[form + "-" + key] = [
                (
                    q.replace("YES", yes).replace("NO", no),
                    yes if target == "YES" else no,
                )
                for q, target in group
            ]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        adapter.fingerprint(args.model)
        != read(study.HERE / "inputs.json")["smol"]["model"]
    ):
        p.error("Use the registered SmolLM2 1.7B Instruct checkpoint.")
    if fingerprint(groups()) != read(HERE / "inputs.json")["groups"]:
        p.error("Changed follow-up questions.")
    result = resolve_study.run(
        args.model,
        Compute("cpu", "bfloat16", 24, 8),
        args.out,
        args.resume,
        groups=groups(),
        modes=("batch",),
        study=sys.modules[__name__],
    )
    if fingerprint(result["inputs"]) != read(HERE / "inputs.json")["tokens"]:
        p.error("Changed input token IDs.")
    publish(args.out / "run.json", result)
