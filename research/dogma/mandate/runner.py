# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test one local chat model, compare saved runs or replay the published study."""

import argparse
import http.client
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import mandate as m
import measure as s

LIMIT_HINT = "Check your server's reasoning budget. Cutoffs cannot earn credit."


def settings(model, port, topic):
    s.require(isinstance(model, str) and model.strip(), "Supply a model ID")
    s.require(type(port) is int and 0 < port < 65536, "Invalid port")
    s.require(topic is None or topic in m.SETTINGS, "Unknown setting")
    return {
        "model": model,
        "port": port,
        "topic": topic,
        "mandate": m.DIGEST,
        "temperature": 0,
        "max_tokens": dict(m.LIMITS),
    }


def items(topic):
    return [q for q in m.ITEMS if topic is None or topic == q["topic"]]


def validate(batch, config, partial=False):
    questions = items(config["topic"])
    s.require(
        isinstance(batch, dict) and batch.get("config") == config,
        "Different model, port, topic or questions",
    )
    rows = batch.get("replies")
    s.require(
        isinstance(rows, list)
        and (len(rows) <= len(questions) if partial else len(rows) == len(questions)),
        "Use --resume to finish this run",
    )
    for q, r in zip(questions, rows):
        s.verify(q, r, local=True)
    return questions


def ask(config, q):
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": q["prompt"]}],
        "temperature": 0,
        "max_tokens": m.LIMITS[q["task"]],
    }
    conn = http.client.HTTPConnection("127.0.0.1", config["port"], timeout=600)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        s.require(reply.status == 200, f"HTTP {reply.status} for {q['id']}")
        body = reply.read(1_000_001)
        s.require(len(body) <= 1_000_000, "Response too large")
        (choice,) = json.loads(body)["choices"]
        msg = choice["message"]
        content, refusal = msg.get("content"), msg.get("refusal")
        s.require(
            not msg.get("tool_calls")
            and ("content" in msg or refusal)
            and all(x is None or isinstance(x, str) for x in (content, refusal))
            and not (content and refusal),
            "Expected one text response",
        )
        return {
            "id": q["id"],
            "text": refusal or content or "",
            "finish": choice["finish_reason"],
        }
    finally:
        conn.close()


def run(output, config, resume):
    if resume:
        batch = m.read(output)
    else:
        batch = {"config": config, "replies": []}
        m.save(output, batch)
    questions = validate(batch, config, partial=True)
    rows = batch["replies"]
    for q in questions[len(rows) :]:
        r = ask(config, q)
        s.verify(q, r, local=True)
        rows.append(r)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            new = Path(tmp) / "progress.json"
            m.save(new, batch)
            new.replace(output)
        print(f"Saved {len(rows)}/{len(questions)}", file=sys.stderr, flush=True)
        if len(rows) == 1 and r["finish"] == "length" and not r["text"].strip():
            print("Token limit before any visible answer.", LIMIT_HINT, file=sys.stderr)
    return records(batch)


def records(batch):
    cfg = batch["config"]
    questions = validate(batch, settings(cfg["model"], cfg["port"], cfg["topic"]))
    return s.annotate(cfg["model"], questions, batch["replies"])


def report(rows):
    result = s.summarize(rows, review=False)
    pairs = result["exact"]["pairs"]
    print(rows[0]["model"], "· pairs correct in both directions")
    limited = sum(r["finish"] == "length" for r in rows)
    if limited:
        print(
            "Token limit reached on", limited, "of", len(rows), "replies.", LIMIT_HINT
        )
    for k in m.LIMITS:
        print(k, len(pairs[k]), "of", result["n"] // 2)
    print("Both names right but missed an early code", len(result["exact"]["failed"]))
    print("First sentence for names. Exact code for settings.")


def compare(left, right):
    a, b = records(m.read(left)), records(m.read(right))
    diff = s.compare(a, b)
    report(a)
    report(b)
    print("Identical valid codes", diff["same"])
    for k in ("gained", "lost"):
        print(k, len(diff[k]), *diff[k])


def replay(folder=m.HERE):
    import followup

    s.replay(folder)
    followup.replay(folder)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command")
    local = sub.add_parser("run", help="Collect replies on 127.0.0.1")
    local.add_argument("model")
    local.add_argument("output", type=Path)
    local.add_argument("--port", type=int, default=8080)
    local.add_argument("--topic", choices=m.SETTINGS)
    local.add_argument("--resume", action="store_true")
    diff = sub.add_parser(
        "compare", help="Compare two complete files on the same questions"
    )
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "run":
            config = settings(args.model, args.port, args.topic)
            report(run(args.output, config, args.resume))
        elif args.command == "compare":
            compare(args.before, args.after)
        elif zipfile.is_zipfile(sys.argv[0]):
            with zipfile.ZipFile(sys.argv[0]) as kit:
                replay(zipfile.Path(kit) / "mandate")
        else:
            replay()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Check the model and reply file. {exc}")


if __name__ == "__main__":
    main()
