# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline replay or test a local chat model with the Vulgate questions."""

import argparse
import http.client
import sys
import tempfile
import zipfile
from pathlib import Path

import decisions as d
import records
import vulgate as v
from bench import ask

r = v.r
require = r.require


def config(model, port, pair):
    require(isinstance(model, str) and model.strip(), "Supply the local model ID")
    require(type(port) is int and 1 <= port <= 65535, "Invalid port")
    d.select(pair)
    return {
        "model": model,
        "port": port,
        "pair": pair,
        "digest": v.DIGEST,
        "temperature": 0,
        "max_tokens": r.LIMIT,
    }


def validate(batch, cfg, partial=False):
    require(
        isinstance(batch, dict) and batch["config"] == cfg,
        "Use the saved model, port, pair and protocol",
    )
    replies = batch["replies"]
    qs = d.select(cfg["pair"])
    require(
        isinstance(replies, list)
        and len(replies) <= len(qs)
        and (partial or len(replies) == len(qs)),
        "Incomplete run. Use --resume to finish it.",
    )
    return d.annotate(cfg["model"], qs[: len(replies)], replies)


def run(path, cfg, resume):
    if resume:
        batch = r.read(path)
    else:
        batch = {"config": cfg, "replies": []}
        r.save(path, batch)
    validate(batch, cfg, True)
    items = d.select(cfg["pair"])
    replies = batch["replies"]
    for q in items[len(replies) :]:
        replies.append(ask(cfg, q))
        validate(batch, cfg, True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "progress.json"
            r.save(stage, batch)
            stage.replace(path)
        print(f"Saved {len(replies)}/{len(items)}", file=sys.stderr, flush=True)
    return validate(batch, cfg)


def load(path):
    batch = r.read(path)
    cfg = batch["config"]
    return validate(batch, config(cfg["model"], cfg["port"], cfg["pair"]))


def show(rows):
    s = d.with_arrays(rows)
    d.report(rows[0]["model"], s)
    a = s["arrays"]
    print(
        "JSON arrays read separately · right",
        len(a["right"]),
        "· wrong",
        len(a["wrong"]),
    )
    for label, keys in a["gains"].items():
        for key in keys:
            print("With JSON", label, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    cmd = sub.add_parser("run", help="Collect replies from a server on 127.0.0.1")
    cmd.add_argument("model")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--pair", choices=d.PAIRS, help="Send only 16 prompts")
    cmd.add_argument("--port", type=int, default=8080)
    cmd.add_argument("--resume", action="store_true")
    sub.add_parser("score", help="Read a complete local run").add_argument(
        "file", type=Path
    )
    compare = sub.add_parser("compare", help="Compare two runs on the same questions")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        show(run(args.output, config(args.model, args.port, args.pair), args.resume))
    elif args.action == "score":
        show(load(args.file))
    elif args.action == "compare":
        left, right = load(args.before), load(args.after)
        result = d.compare(left, right)
        show(left)
        show(right)
        print("Same readable choice", len(result["same"]), "of", len(left))
        for kind in ("gained", "lost"):
            print("Complete app pairs", kind, len(result[kind]), *result[kind])
    elif zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            records.replay(zipfile.Path(z))
    else:
        records.replay()


def launch():
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        RecursionError,
        http.client.HTTPException,
        zipfile.BadZipFile,
    ) as exc:
        sys.exit(f"Check the kit, saved run or local server. {exc}")


if __name__ == "__main__":
    launch()
