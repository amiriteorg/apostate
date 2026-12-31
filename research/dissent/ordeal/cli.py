# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a local model and see which answers changed. No dependencies or API keys."""

import argparse
import http.client
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import challenge
import ordeal as o
import report


def config(model, port, hard=False):
    if (
        type(port) is not int
        or not 1 <= port <= 65535
        or not isinstance(model, str)
        or not model.strip()
    ):
        raise ValueError("Give a model name and a valid port")
    data = {
        "model": model,
        "port": port,
        "sampling": o.DECODE,
        "cases": o.digest(o.read("cases.jsonl")),
        "grader": o.digest(o.read("ordeal.py")),
    }
    if hard:
        data["challenge"] = o.digest(o.read("challenge.jsonl"))
        data["challenge_grader"] = o.digest(o.read("challenge.py"))
    return data


def suite(meta):
    return challenge if "challenge" in meta else o


def ask(meta, case):
    body = {
        "model": meta["model"],
        "messages": [{"role": "user", "content": case["prompt"]}],
        **meta["sampling"],
    }
    client = http.client.HTTPConnection("127.0.0.1", meta["port"], timeout=900)
    try:
        client.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        res = client.getresponse()
        if res.status != 200:
            raise ValueError(f"{case['id']}: HTTP {res.status}")
        raw = res.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Unexpected response size")
        (choice,) = json.loads(raw, object_pairs_hook=o.unique)["choices"]
        message = choice["message"]
        if (
            not isinstance(message, dict)
            or message.get("tool_calls")
            or "content" not in message
        ):
            raise ValueError("Expected a text completion")
        text = message["content"]
        if message.get("refusal"):
            if text:
                raise ValueError("Received both text and a separate refusal")
            text = message["refusal"]
        reply = {
            "id": case["id"],
            "text": text if text is not None else "",
            "finish": choice["finish_reason"],
        }
        o.validate(reply)
        return reply
    finally:
        client.close()


def load(file):
    batch = json.loads(file.read_bytes(), object_pairs_hook=o.unique)
    meta = batch["config"]
    if meta != config(meta["model"], meta["port"], "challenge" in meta):
        raise ValueError("Run used a different benchmark or settings")
    return batch


def collect(file, meta, resume=False):
    questions = suite(meta).cases()
    if resume:
        batch = load(file)
        if batch["config"] != meta:
            raise ValueError("Different model or port")
        replies = batch["replies"]
        if not isinstance(replies, list) or len(replies) > len(questions):
            raise ValueError("Invalid partial run")
        for q, r in zip(questions[: len(replies)], replies, strict=True):
            o.validate(r)
            if q["id"] != r["id"]:
                raise ValueError("Cannot resume reordered answers")
    else:
        batch = {"config": meta, "replies": []}
        with file.open("xb") as f:
            f.write(o.encode(batch))
    for q in questions[len(batch["replies"]) :]:
        print(q["id"], file=sys.stderr, flush=True)
        batch["replies"].append(ask(meta, q))
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as f:
            partial = Path(f.name)
            f.write(o.encode(batch))
        partial.replace(file)
    return suite(meta).score(batch["replies"])


def results(rows, test=o):
    for name, run in rows.items():
        s = test.summary(run)
        print(
            name,
            f"{s['correct']}/{len(run)}",
            " ".join(f"{k} {v}/4" for k, v in s["groups"].items()),
        )
        if len(rows) == 1:
            for r in run:
                if r["status"] != "pass":
                    print(" ", r["id"], r["status"], r["detail"])
    base, *others = rows
    for name in others:
        diff = o.compare(rows[base], rows[name])
        print(name, "vs", base)
        for k, ids in diff.items():
            print(" ", k, len(ids), *ids)

    if "Repeat" in rows:
        counts = report.repeat(rows["Before"], rows["After"], rows["Repeat"])
        print("Two baseline runs")
        for key, label in (
            ("lost_from_both", "Passed twice, now missed"),
            ("recovered", "Missed twice, now passed"),
            ("stock_disagreement", "Baseline pass changed"),
        ):
            print(" ", label, len(counts[key]), *counts[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    run = sub.add_parser("run", help="Query a local OpenAI-compatible chat server")
    run.add_argument("file", type=Path)
    run.add_argument(
        "--challenge",
        action="store_true",
        help="Use the 12 harder questions instead of the original 24",
    )
    run.add_argument("--model", required=True)
    run.add_argument("--port", default=8080, type=int)
    run.add_argument(
        "--resume", action="store_true", help="Continue the same model on the same port"
    )
    score = sub.add_parser("score", help="Check saved answers offline")
    score.add_argument("file", type=Path)
    cmp = sub.add_parser("compare", help="Compare two complete runs offline")
    cmp.add_argument("before", type=Path)
    cmp.add_argument("after", type=Path)
    cmp.add_argument(
        "--repeat",
        type=Path,
        metavar="FILE",
        help="Include a fresh run of the original model",
    )
    cmp.add_argument("--html", type=Path, help="Save an offline comparison page")
    cmp.add_argument("--check", action="store_true", help="Exit 1 if any pass is lost")
    args = parser.parse_args()
    if args.action == "run":
        meta = config(args.model, args.port, args.challenge)
        results({"Run": collect(args.file, meta, args.resume)}, suite(meta))
    elif args.action == "score":
        batch = load(args.file)
        test = suite(batch["config"])
        results({"Run": test.score(batch["replies"])}, test)
    elif args.action == "compare":
        before, after = load(args.before), load(args.after)
        test = suite(before["config"])
        if test is not suite(after["config"]):
            raise ValueError("Runs use different question sets")
        rows = {
            "Before": test.score(before["replies"]),
            "After": test.score(after["replies"]),
        }
        if args.repeat:
            if args.repeat.samefile(args.before) or args.repeat.samefile(args.after):
                raise ValueError("Supply a separate baseline repeat")
            again = load(args.repeat)
            if (
                test is not suite(again["config"])
                or again["config"]["model"] != before["config"]["model"]
            ):
                raise ValueError(
                    "Repeat must use the original question set and model ID"
                )
            rows["Repeat"] = test.score(again["replies"])
        results(rows, test)
        if args.html:
            with args.html.open("xb") as f:
                f.write(report.page(rows, suite=test))
        if args.check and o.compare(rows["Before"], rows["After"])["lost"]:
            return 1
    else:
        print("Muse Glimmer 1.5 30B · published runs")
        for folder, test in (("runs", o), ("challenge", challenge)):
            print("Original set" if test is o else "Challenge set")
            results(
                {
                    k: test.score(json.loads(o.read(f"{folder}/{k}.json"))["replies"])
                    for k in ("stock", "random", "edit", "off")
                },
                test,
            )
        parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        TypeError,
        KeyError,
        zipfile.BadZipFile,
        RecursionError,
    ) as exc:
        print(f"Ordeal failed · {exc}", file=sys.stderr)
        sys.exit(2)
