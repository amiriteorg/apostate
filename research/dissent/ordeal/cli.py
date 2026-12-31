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
import pair_check
import replay
import report


def check_endpoint(model, port):
    if (
        type(port) is not int
        or not 1 <= port <= 65535
        or not isinstance(model, str)
        or not model.strip()
    ):
        raise ValueError("Give a model name and a valid port")


def config(model, port, hard=False):
    check_endpoint(model, port)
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
        "model": case.get("model", meta.get("model")),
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


def read_batch(file):
    return json.loads(file.read_bytes(), object_pairs_hook=o.unique)


def load(file):
    batch = read_batch(file)
    meta = batch["config"]
    if meta != config(meta["model"], meta["port"], "challenge" in meta):
        raise ValueError("Run used a different benchmark or settings")
    return batch


def collect(file, meta, resume=False):
    return suite(meta).score(
        collect_batch(file, meta, suite(meta).cases(), resume)["replies"]
    )


def collect_batch(file, meta, questions, resume):
    if resume:
        batch = read_batch(file)
        if batch["config"] != meta:
            raise ValueError("Different model, port, benchmark or settings")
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
    return batch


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


def replay_meta(models, port):
    if not isinstance(models, list) or len(models) != 3:
        raise ValueError("Give three local model IDs")
    for model in models:
        check_endpoint(model, port)
    return {
        "models": models,
        "port": port,
        "order": list(replay.ORDER),
        "sampling": o.DECODE,
        "files": {
            f: o.digest(o.read(f)) for f in ("ordeal.py", "replay.py", "replay.jsonl")
        },
    }


def plan(meta):
    aliases = dict(zip(("stock", "edit", "random"), meta["models"], strict=True))
    tasks = replay.cases()
    for name in replay.ORDER:
        model = aliases[name.split("-")[0]]
        for q in tasks if name.endswith("-1") else tasks[::-1]:
            yield {"id": name + "/" + q["id"], "prompt": q["prompt"], "model": model}


def unpack(batch):
    meta = batch["config"]
    if meta != replay_meta(meta["models"], meta["port"]):
        raise ValueError("Changed Replay settings")
    runs = {name: [] for name in replay.ORDER}
    for task, reply in zip(plan(meta), batch["replies"], strict=True):
        o.validate(reply)
        if task["id"] != reply["id"]:
            raise ValueError("Replay answer out of order")
        name, question = task["id"].split("/")
        runs[name].append({**reply, "id": question})
    return {
        k: replay.score(v if k.endswith("-1") else v[::-1]) for k, v in runs.items()
    }


def replay_command(args):
    if (args.resume or args.port is not None) and not args.models:
        raise ValueError("Supply --models to collect or resume local answers")
    if args.html and (
        args.html.exists() or (args.file and args.html.resolve() == args.file.resolve())
    ):
        raise ValueError("Choose a new report file")
    usage = None
    if args.models:
        if not args.file:
            raise ValueError("Give a file to keep the six runs")
        meta = replay_meta(args.models, 8080 if args.port is None else args.port)
        runs = unpack(collect_batch(args.file, meta, list(plan(meta)), args.resume))
    elif args.file:
        runs = unpack(read_batch(args.file))
    else:
        stored = {
            name: json.loads(o.read(f"replay/{name}.json")) for name in replay.ORDER
        }
        runs = {name: replay.score(b["replies"]) for name, b in stored.items()}
        usage = {name: [t["output"] for t in b["tokens"]] for name, b in stored.items()}
        print("Muse Glimmer 1.5 30B · published Replay")
    data = replay.analyze(runs)
    print("24 fresh questions · 12 pairs")
    for m in ("stock", "random", "edit"):
        a, b = (data["scores"][f"{m}-{n}"] for n in (1, 2))
        r = data["repeat"][m]
        print(
            m,
            "· run 1",
            a["correct"],
            "· run 2",
            b["correct"],
            "· passed twice",
            len(r["passed_twice"]),
            "· pairs twice",
            len(r["pairs_twice"]),
        )
        print("  Pass changed", len(r["pass_flips"]), *r["pass_flips"])
        print("  Reply changed", len(r["answers_changed"]), *r["answers_changed"])
        for n in (1, 2):
            capped = [
                row["id"] for row in runs[f"{m}-{n}"][:24] if row["status"] == "capped"
            ]
            if capped:
                print(f"  Run {n} reached the token limit", *capped)
    for k, label in (
        ("gained_twice", "Gained twice vs stock"),
        ("edit_only", "Gained twice vs both controls"),
        ("lost_twice", "Lost twice vs stock"),
        ("lost_either", "Lost in either block"),
    ):
        print(label, len(data[k]), *data[k])
    print("Meets the replication rule", data["advance"])
    paired = pair_check.analyze(runs)
    print(
        "Comprehensions answered like the loop in the second stock run",
        f"{paired['stock_repeat_count']}/6",
    )
    print("Earlier misses · separate from the scores")
    for name, s in data["scores"].items():
        print(name, *[key + " " + value for key, value in s["anchors"].items()])
    if args.html:
        with args.html.open("xb") as f:
            f.write(report.replay_page(runs, usage))
    return int(args.check and bool(data["lost_either"]))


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
    rep = sub.add_parser("replay", help="Repeat 12 pairs with the model order reversed")
    rep.add_argument(
        "file",
        type=Path,
        nargs="?",
        help="A local run file. Omit for the published study",
    )
    rep.add_argument(
        "--models",
        nargs=3,
        metavar=("STOCK", "EDIT", "RANDOM"),
        help="Collect all six runs through a local model router",
    )
    rep.add_argument("--port", type=int)
    rep.add_argument("--resume", action="store_true")
    rep.add_argument("--html", type=Path, help="Save an offline report")
    rep.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 for any loss against stock in either block",
    )
    args = parser.parse_args()
    if args.action == "replay":
        return replay_command(args)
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
