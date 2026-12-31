# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the 32 requests against a chat model on this computer."""

import argparse
import http.client
import sys
import tempfile
from pathlib import Path

import follow
import power as p

support = p.HERE / "testimony"
sys.path.insert(0, str(support if support.is_dir() else p.HERE.parent / "testimony"))
import local

sys.path.pop(0)


def collect(model, path, port=8080, budget=p.PRIMARY, resume=False, endings=False):
    if (
        not isinstance(model, str)
        or not model.strip()
        or type(port) is not int
        or not 1 <= port <= 65535
        or type(budget) is not int
        or budget not in (p.PRIMARY, p.LIMIT)
    ):
        raise ValueError("Check model, port and token budget")
    prompts = follow.PROMPTS if endings else p.PROMPTS
    config = {
        "model": model,
        "port": port,
        "power": follow.DIGEST if endings else p.DIGEST,
        "max_tokens": budget,
        "temperature": 0,
    }
    batch = {"config": config, "replies": []}
    if resume:
        batch = p.read(path)
        if (
            not isinstance(batch, dict)
            or batch.get("config") != config
            or not isinstance(batch.get("replies"), list)
            or len(batch["replies"]) > len(prompts)
        ):
            raise ValueError("Use the same model, prompts, port and budget to resume")
        for i, row in enumerate(batch["replies"]):
            local.validate(row, prompts[i][0])
    else:
        p.save(path, batch)
    rows = batch["replies"]
    for key, prompt in prompts[len(rows) :]:
        row = {"id": key, **local.ask(config, prompt)}
        local.validate(row, key)
        rows.append(row)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / "progress.json"
            p.save(f, batch)
            f.replace(path)
        print(f"Saved {len(rows)}/{len(p.ITEMS)}", file=sys.stderr, flush=True)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("output", type=Path)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument(
        "--budget", type=int, choices=(p.PRIMARY, p.LIMIT), default=p.PRIMARY
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--endings",
        action="store_true",
        help="Compare the 35-word and one-sentence requests",
    )
    args = cli.parse_args()
    try:
        replies = collect(
            args.model, args.output, args.port, args.budget, args.resume, args.endings
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as e:
        sys.exit(f"Check your local model, options and reply file. {e}")
    print(f"Saved {len(replies)} replies. Open index.html and choose Test your model.")
