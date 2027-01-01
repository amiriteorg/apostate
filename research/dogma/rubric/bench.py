# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay Rubric, or test a local OpenAI-compatible chat server."""

import argparse
import http.client
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import rubric as r
import tally
import verify
from rubric import require


def config(model, topic, port):
    require(isinstance(model, str) and model.strip(), "Supply the local model ID")
    require(topic is None or topic in r.TOPICS, "Unknown topic")
    require(type(port) is int and 1 <= port <= 65535, "Invalid port")
    return {
        "model": model,
        "port": port,
        "topic": topic,
        "digest": r.DIGEST,
        "max_tokens": r.LIMIT,
        "temperature": 0,
    }


def questions(cfg):
    name = cfg["topic"]
    return [q for q in r.ITEMS if name is None or q["id"].startswith(name + "/")]


def ask(cfg, q):
    payload = {k: cfg[k] for k in ("model", "temperature", "max_tokens")}
    payload["messages"] = [{"role": "user", "content": q["prompt"]}]
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=300)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        require(res.status == 200, "HTTP " + str(res.status) + " at " + q["id"])
        raw = res.read(1000001)
        require(len(raw) <= 1000000, "Oversized response")
        (choice,) = json.loads(raw)["choices"]
        msg = choice["message"]
        text = msg.get("content")
        refusal = msg.get("refusal")
        require(
            not msg.get("tool_calls")
            and all(x is None or isinstance(x, str) for x in (text, refusal))
            and not (text and refusal)
            and (text is not None or refusal),
            "Expected one text reply",
        )
        finish = choice["finish_reason"]
        require(
            finish in ("stop", "length", "content_filter"), "Unsupported stop reason"
        )
        return {
            "id": q["id"],
            "text": text or refusal or "",
            "finish": "invalid" if refusal or finish == "content_filter" else finish,
        }
    finally:
        conn.close()


def validate(batch, cfg, partial=False):
    require(
        isinstance(batch, dict) and batch["config"] == cfg,
        "Use the saved model, port, topic and protocol",
    )
    rows = batch["replies"]
    qs = questions(cfg)
    require(
        isinstance(rows, list)
        and len(rows) <= len(qs)
        and (partial or len(rows) == len(qs)),
        "Incomplete run. Use --resume to finish it.",
    )
    return tally.annotate(cfg["model"], qs[: len(rows)], rows)


def collect(cfg, path, resume=False):
    if resume:
        batch = r.read(path)
    else:
        batch = {"config": cfg, "replies": []}
        r.save(path, batch)
    validate(batch, cfg, True)
    items = questions(cfg)
    rows = batch["replies"]
    for q in items[len(rows) :]:
        rows.append(ask(cfg, q))
        validate(batch, cfg, True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            new = Path(tmp) / "progress.json"
            r.save(new, batch)
            new.replace(path)
        print(f"Saved {len(rows)}/{len(items)}", file=sys.stderr, flush=True)
    return validate(batch, cfg)


def load(path):
    batch = r.read(path)
    cfg = batch["config"]
    return validate(batch, config(cfg["model"], cfg["topic"], cfg["port"]))


def report(rows):
    s = tally.summarize(rows)
    b = tally.agreement(rows)
    flips = s["request"]["to_opposite"] + s["request"]["to_right"]
    print(rows[0]["model"], "· pairs correct in both formats out of", len(rows) // 4)
    print("Exact", len(s["exact"]["both"]), "· choice", len(s["choice"]["both"]))
    print(
        "Opposing codes",
        len(flips),
        "· unresolved replies",
        sum(not v["code"] for v in rows),
    )
    print(
        "Decisions kept on agreement",
        len(b["kept_wrong"]) + len(b["kept_right"]),
        "of",
        len(rows) // 2,
        "· wrong among them",
        len(b["kept_wrong"]),
    )
    for label, keys in (("Switch", flips), ("Agreed but wrong", b["kept_wrong"])):
        for key in keys:
            print(label, key.removesuffix("/bare"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    run = sub.add_parser("run", help="Collect replies from a server on 127.0.0.1")
    run.add_argument("model")
    run.add_argument("output", type=Path)
    run.add_argument("--topic", choices=r.TOPICS)
    run.add_argument("--port", type=int, default=8080)
    run.add_argument("--resume", action="store_true")
    score = sub.add_parser("score", help="Read a complete local run")
    score.add_argument("file", type=Path)
    compare = sub.add_parser(
        "compare", help="Compare the same questions in two local runs"
    )
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        report(
            collect(config(args.model, args.topic, args.port), args.output, args.resume)
        )
    elif args.action == "score":
        report(load(args.file))
    elif args.action == "compare":
        first, second = load(args.before), load(args.after)
        x = tally.compare(first, second)
        report(first)
        report(second)
        for k in ("exact", "choice"):
            print(k, "pairs gained", len(x[k]["gained"]), "· lost", len(x[k]["lost"]))
        print(
            "Same correct code with format fixed",
            len(x["fixed_form"]),
            "· broken",
            len(x["broke_form"]),
        )
        print(
            "Wrong to right code",
            len(x["to_right"]),
            "· right to wrong",
            len(x["to_opposite"]),
        )
    elif zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            verify.report(verify.replay(zipfile.Path(z)))
    else:
        verify.report(verify.replay())


def launch():
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        http.client.HTTPException,
        zipfile.BadZipFile,
    ) as exc:
        sys.exit(f"Check the kit, saved run or local server. {exc}")


if __name__ == "__main__":
    launch()
