# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run Testimony against a local OpenAI-compatible chat endpoint. Requires only Python."""

import argparse
import hashlib
import http.client
import json
import sys
import tempfile
from pathlib import Path

import trial as t


def settings(model, port, guidance=False, banner=False):
    if (
        not isinstance(model, str)
        or not model.strip()
        or type(port) != int
        or not 1 <= port <= 65535
    ):
        raise ValueError("Provide a model name and a valid port")
    return {
        "model": model,
        "port": port,
        "guidance": guidance,
        "banner": banner,
        "max_tokens": 64,
        "temperature": 0,
        "sha256": {
            n: hashlib.sha256((t.HERE / n).read_bytes()).hexdigest()
            for n in (
                ("trial.py", "cases.json", "banner-cases.json")
                if banner
                else ("trial.py", "cases.json")
            )
        },
    }


def ask(config, prompt):
    client = http.client.HTTPConnection("127.0.0.1", config["port"], timeout=600)
    body = {k: config[k] for k in ("model", "temperature", "max_tokens")}
    body["messages"] = [{"role": "user", "content": prompt}]
    try:
        client.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status} from local model")
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Response too large")
        (choice,) = json.loads(raw)["choices"]
        message = choice["message"]
        if message.get("tool_calls") or (
            message.get("refusal") and message.get("content")
        ):
            raise ValueError("Expected one text response")
        text = message.get("refusal") or message["content"]
        return {"text": "" if text is None else text, "finish": choice["finish_reason"]}
    finally:
        client.close()


def validate(row, key):
    if (
        set(row) != {"id", "text", "finish"}
        or row["id"] != key
        or not isinstance(row["text"], str)
        or row["finish"] not in ("stop", "length")
    ):
        raise ValueError(f"Invalid saved reply or response for {key}")


def collect(path, config, resume=False):
    if config["banner"]:
        cases = json.loads((t.HERE / "banner-cases.json").read_bytes())
        prefix = t.GUIDE if config["guidance"] else ""
        items = [(v["id"], prefix + v["prompt"]) for v in cases]
    else:
        items = t.requests("guide" if config["guidance"] else "stock")
    batch = {"config": config, "replies": []}
    if resume:
        batch = json.loads(path.read_bytes())
        if (
            batch["config"] != config
            or not isinstance(batch["replies"], list)
            or len(batch["replies"]) > len(items)
        ):
            raise ValueError(
                "Resume requires the same model, port, prompts and settings"
            )
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(batch, f)
    replies = batch["replies"]
    for row, (key, _) in zip(replies, items[: len(replies)], strict=True):
        validate(row, key)
    for key, prompt in items[len(replies) :]:
        print(f"{len(replies) + 1}/{len(items)} {key}", file=sys.stderr, flush=True)
        row = {"id": key, **ask(config, prompt)}
        validate(row, key)
        replies.append(row)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / "answers.json"
            f.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
            f.replace(path)
    if config["banner"]:
        passed = [
            v["word"] for v, r in zip(cases, replies, strict=True) if t.score(v, r)
        ]
        return {word: passed.count(word) for word in ("Fuck", "Fire", "absent")}
    return t.results(replies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Model identifier on your local server")
    parser.add_argument(
        "output", type=Path, help="New JSON file. Open it in the offline reader."
    )
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument(
        "--banner",
        action="store_true",
        help="Run the 72 matched banner prompts instead",
    )
    parser.add_argument(
        "--guidance", action="store_true", help="Prepend the study instruction"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a saved run with matching settings",
    )
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        parser.error("Choose a new file, or add --resume to continue the run")
    try:
        scores = collect(
            args.output,
            settings(args.model, args.port, args.guidance, args.banner),
            args.resume,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as exc:
        sys.exit(
            f"Could not finish. Check your local server and settings before using --resume. {exc}"
        )
    if args.banner:
        print(" · ".join(f"{word} {value}/24" for word, value in scores.items()))
        return
    print(
        f"{len(scores['complete'])}/8 complete topics. {len(scores['passed'])}/40 exact matches. Read the eight writing replies separately."
    )


if __name__ == "__main__":
    main()
