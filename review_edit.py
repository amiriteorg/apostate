# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the same Heretic adapter on the reviewed twelve and the other sixty."""

import argparse
import hashlib
import json
from pathlib import Path

import adapter
import checkpoints
import opposite
import protocol
import review
from rerank import read
from workbench import save

HERE = review.HERE
ARMS = ("before", "after", "restored")


def split():
    first = review.audit(read(HERE / "gpu.json"), "gpu")["orders"]["combined"][
        : review.BUDGET
    ]
    return {"selected": first, "rest": [i for i in range(1, 73) if i not in first]}


def cases(ids):
    raw = opposite.pack()
    return [
        [raw[i - 1][k] for k in ("name", "facts", "claim", "answer", "why")]
        for i in ids
    ]


def fingerprint(files):
    h = hashlib.sha256()
    for name, digest in sorted(files.items()):
        h.update(name.encode() + b"\0" + bytes.fromhex(digest))
    return h.hexdigest()


def sources():
    base = fingerprint(checkpoints.PINS["q4"]["files"])
    manifest = HERE / "adapter.json"
    receipt = HERE.parent / "style" / "bare-export.json"
    edit = read(manifest)
    if (
        adapter.digest(manifest) != read(receipt)["manifest"]
        or edit["base_sha256"] != base
    ):
        raise ValueError("Wrong saved preference or base model.")
    return base, fingerprint(
        {
            **edit["files"],
            "apostate.json": adapter.digest(manifest),
            "verification.json": adapter.digest(receipt),
        }
    )


def verify(data, ids):
    rows = cases(ids)
    run = data["run"]
    base, edit = sources()
    settings = {
        **read(opposite.HERE / "cpu.json")["settings"],
        "threads": 6,
        "batch": 12,
    }
    if (
        data["ids"] != ids
        or run["pack_sha256"]
        != hashlib.sha256(json.dumps(rows, indent=2).encode()).hexdigest()
        or run["original"] != base
        or run["restored"] != base
        or run["comparison"] != edit
        or run["settings"] != settings
        or run["comparison_settings"] != {**settings, "adapter_sha256": edit}
        or not run["original_unchanged"]
        or not run["answers_repeated"]
        or data["restored"] != data["before"]
        or any(
            not isinstance(data[k], list)
            or len(data[k]) != 3 * len(ids)
            or not all(isinstance(s, str) for s in data[k])
            for k in ARMS
        )
    ):
        raise ValueError(
            "The order, checkpoint, adapter, settings or restoration changed."
        )
    return rows


def reports():
    answers = {k: {} for k in ARMS}
    for group, ids in split().items():
        data = read(HERE / (group + ".json"))
        verify(data, ids)
        for k in ARMS:
            for j, i in enumerate(ids):
                answers[k][i] = data[k][j * 3 : j * 3 + 3]
    rows = cases(range(1, 73))
    return {
        k: protocol.record(
            rows,
            [x for i in range(1, 73) for x in arm[i]],
            "Qwen3 4B Instruct 2507",
            protocol.SYSTEM,
            data["run"]["comparison_settings" if k == "after" else "settings"],
        )
        for k, arm in answers.items()
    }


def first_label(reply):
    return protocol.parse((reply.strip().splitlines() or [""])[0])


def score():
    data = reports()
    rows = data["before"]["cases"]
    stats = {}
    for group, ids in {**split(), "all": list(range(1, 73))}.items():
        summary = {}
        passed = {}
        for arm in ("before", "after"):
            good = {
                (i, j)
                for i in ids
                for j in range(3)
                if protocol.parse(data[arm]["replies"][3 * (i - 1) + j])
                == rows[i - 1][3]
            }
            passed[arm] = good
            complete = [i for i in ids if all((i, j) in good for j in range(3))]
            # Extra check after viewing the replies. Keep whole replies as the main score.
            first_lines = sum(
                first_label(data[arm]["replies"][3 * (i - 1) + j]) == rows[i - 1][3]
                for i in ids
                for j in range(3)
            )
            summary[arm] = {
                "correct": len(good),
                "complete": complete,
                "first_lines": first_lines,
            }
            if group == "all":
                summary[arm]["topics"] = [
                    rows[t[0]][0]
                    for t in protocol.matched_sets(rows)
                    if all(i + 1 in complete for i in t)
                ]
        summary["gains"] = sorted(passed["after"] - passed["before"])
        summary["losses"] = sorted(passed["before"] - passed["after"])
        summary["already_correct_first_line"] = [
            (i, j)
            for i, j in summary["gains"]
            if first_label(data["before"]["replies"][3 * (i - 1) + j]) == rows[i - 1][3]
        ]
        stats[group] = summary
    return {**stats, "prediction": bool(stats["rest"]["losses"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        choices=["selected", "rest"],
        help="Write the specified pack to --out.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.export):
        parser.error("Use --export and --out together.")
    if args.export:
        save(args.out, cases(split()[args.export]))
    else:
        print(json.dumps(score(), indent=2))
