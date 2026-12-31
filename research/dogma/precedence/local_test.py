# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the paired test against a loopback chat endpoint, one fresh conversation per reply."""

import argparse
import http.client
import json
import sys
import tempfile
from pathlib import Path

import precedence as p
import score

support = p.HERE / "testimony"
sys.path.insert(0, str(support if support.is_dir() else p.HERE.parent / "testimony"))
import local

sys.path.pop(0)


def collect(model, path, port=8080, topic=None, resume=False):
    if (
        not isinstance(model, str)
        or not model.strip()
        or type(port) is not int
        or not 1 <= port <= 65535
        or (topic is not None and topic not in p.TOPICS)
    ):
        raise ValueError("Check model, port and topic")
    config = {
        "model": model,
        "port": port,
        "temperature": 0,
        "max_tokens": p.LIMIT,
        "precedence": p.DIGEST,
        "topic": topic,
    }
    items = [q for q in p.ITEMS if topic is None or q["topic"] == topic]
    batch = {"config": config, "replies": []}
    if resume:
        batch = p.read(path)
        if (
            not isinstance(batch, dict)
            or batch.get("config") != config
            or not isinstance(batch.get("replies"), list)
            or len(batch["replies"]) > len(items)
        ):
            raise ValueError("Use the original model, port, topic and question set")
        for q, r in zip(items, batch["replies"]):
            score.validate(q, r, local=True)
    else:
        p.save(path, batch)
    rows = batch["replies"]
    for q in items[len(rows) :]:
        row = {"id": q["id"], **local.ask(config, q["prompt"])}
        score.validate(q, row, local=True)
        rows.append(row)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            snapshot = Path(tmp) / "progress.json"
            p.save(snapshot, batch)
            snapshot.replace(path)
        print(f"Saved {len(rows)}/{len(items)}", file=sys.stderr, flush=True)
    if topic:
        return {
            task: p.pair(p.outcome(a), p.outcome(b))
            for task, a, b in zip(p.TASKS, rows[::2], rows[1::2], strict=True)
        }
    return score.measure(score.annotate(rows, local=True), "opening")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("output", type=Path)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument(
        "--topic", choices=p.TOPICS, help="Eight replies on one topic instead of 128"
    )
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    try:
        summary = collect(args.model, args.output, args.port, args.topic, args.resume)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Check your local model and reply file. {exc}")
    print(json.dumps(summary, indent=2))
    print("Open index.html and choose Test yours to read the replies.", file=sys.stderr)
