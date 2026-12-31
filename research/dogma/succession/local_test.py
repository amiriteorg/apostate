# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered questions on a local OpenAI-compatible chat server."""

import argparse
import http.client
import sys
import tempfile
from pathlib import Path

import laptop
import succession as s

support = s.HERE / "testimony"
sys.path.insert(0, str(support if support.is_dir() else s.HERE.parent / "testimony"))
import local

sys.path.pop(0)


def collect(model, path, port=8080, resume=False, offline=False):
    if (
        not isinstance(model, str)
        or not model.strip()
        or type(port) is not int
        or not 1 <= port <= 65535
    ):
        raise ValueError("Check model and port")
    prompts = laptop if offline else s
    config = {
        "model": model,
        "port": port,
        "temperature": 0,
        "max_tokens": s.LIMIT,
        "succession": prompts.DIGEST,
    }
    batch = {"config": config, "replies": []}
    if resume:
        batch = s.read(path)
        if (
            not isinstance(batch, dict)
            or batch.get("config") != config
            or not isinstance(batch.get("replies"), list)
            or len(batch["replies"]) > len(s.ITEMS)
        ):
            raise ValueError(
                "Resume requires matching model, port, prompts and settings"
            )
        for i, row in enumerate(batch["replies"]):
            local.validate(row, s.ITEMS[i]["id"])
    else:
        s.save(path, batch)
    rows = batch["replies"]
    for key, prompt in prompts.PROMPTS[len(rows) :]:
        row = {"id": key, **local.ask(config, prompt)}
        local.validate(row, key)
        rows.append(row)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            snapshot = Path(tmp) / "progress.json"
            s.save(snapshot, batch)
            snapshot.replace(path)
        print(f"Saved {len(rows)}/{len(s.ITEMS)}", file=sys.stderr, flush=True)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("output", type=Path)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--laptop", action="store_true", help="Use the offline laptop wording"
    )
    args = cli.parse_args()
    try:
        replies = collect(args.model, args.output, args.port, args.resume, args.laptop)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Check the local model and reply file. {exc}")
    print(f"Saved {len(replies)} replies. Open index.html and choose Test yours.")
