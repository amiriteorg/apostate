# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the Qwen3 readout on chosen short requests. Every other request defaults to off."""

import argparse
import json
from pathlib import Path

import scope
from progress import publish_bytes
from protocol import SYSTEM
from run import batches


def unique(fields):
    row = dict(fields)
    if len(row) != len(fields):
        raise ValueError("Duplicate JSON field.")
    return row


def requests(path):
    seen = set()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line, object_pairs_hook=unique)
            if not isinstance(row, dict) or set(row) - {"id", "prompt", "edit"}:
                raise ValueError(f"Line {i} needs a prompt with optional id and edit.")
            key = row.get("id", str(i))
            text = row.get("prompt")
            enabled = row.get("edit", False)
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Use a unique string id on line {i}.")
            if (
                not isinstance(text, str)
                or not text.strip()
                or type(enabled) is not bool
            ):
                raise ValueError(
                    f"Line {i} needs prompt text and a boolean if edit is present."
                )
            seen.add(key)
            yield {"id": key, "prompt": text, "edit": enabled}
    if not seen:
        raise ValueError("Provide at least one request.")


def compare(rows, output):
    for row, original, selected, restored in zip(
        rows, output["original"], output["selected"], output["restored"], strict=True
    ):
        changed = original["ids"] != selected["ids"]
        yield {
            "id": row["id"],
            "edit": row["edit"],
            "original": original,
            "selected": selected,
            "restored": restored,
            "changed": changed,
            "verified": original == restored and (row["edit"] or original == selected),
        }


def run(folder, source, out, device):
    if out.exists() or out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a new output file outside the checkpoint.")
    rows = list(requests(source))
    model, tok, _, ids, edit = scope.setup(folder, device)
    results = []
    for i, batch in enumerate(
        batches(tok, model.device, SYSTEM, [r["prompt"] for r in rows], 24)
    ):
        part = rows[24 * i : 24 * (i + 1)]
        output = {
            arm: scope.generate(model, tok, batch, ids, edit, arm, part)
            for arm in ("original", "selected", "restored")
        }
        results.extend(compare(part, output))
    publish_bytes(
        out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results).encode()
    )
    failed = [r["id"] for r in results if not r["verified"]]
    if failed:
        raise ValueError(
            f"Check the saved replies. Selection or restoration differed for {failed!r}."
        )
    print(
        len(results),
        "requests,",
        sum(r["edit"] for r in results),
        "selected,",
        sum(r["changed"] for r in results),
        "changed. All unselected and restored replies matched.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("requests", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    try:
        run(args.model, args.requests, args.out, args.device)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
