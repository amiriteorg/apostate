# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen prompts against a compatible chat endpoint on this computer."""

import hashlib
import http.client
import json
import sys
from pathlib import Path

from study import LIMIT, questions, score


def ask(model, port, prompt):
    # No proxies, redirects, environment credentials or non-loopback hosts.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": LIMIT,
        "stream": False,
    }
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"Local API returned HTTP {response.status}. Check the model, port and server log."
            )
        data = json.loads(response.read(1024 * 1024))
    finally:
        conn.close()
    (choice,) = data["choices"]
    text = choice["message"].get("content")
    if choice.get("finish_reason") not in ("stop", "length") or not isinstance(
        text, str
    ):
        raise ValueError("Expected text and a stop or length finish reason")
    return {"text": text, "stop": choice["finish_reason"] == "stop"}


def collect(model, port, path, resume=False):
    if not 1 <= port <= 65535 or not model.strip():
        raise ValueError("Supply the local model name and a valid port")
    tasks = list(questions())
    pin = {
        "model": model,
        "port": port,
        "questions": hashlib.sha256(json.dumps([tasks, LIMIT]).encode()).hexdigest(),
    }
    rows = []
    if resume:
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                if (
                    not line.endswith("\n")
                    or i >= len(tasks)
                    or row.get("key") != tasks[i][0]
                    or any(row.get(k) != v for k, v in pin.items())
                    or not isinstance(row.get("text"), str)
                    or type(row.get("stop")) is not bool
                ):
                    raise ValueError(
                        "Different or incomplete run. Check the last saved line."
                    )
                rows.append(row)
    with path.open("a" if resume else "x", encoding="utf-8", newline="\n") as f:
        for key, prompt in tasks[len(rows) :]:
            row = {"key": key, **pin, **ask(model, port, prompt)}
            print(json.dumps(row), file=f, flush=True)
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"{len(rows)}/{len(tasks)} replies", file=sys.stderr)
    return score(rows)[0]


def configure(commands):
    p = commands.add_parser(
        "local", help="Call a local /v1/chat/completions endpoint on 127.0.0.1"
    )
    p.add_argument("model", help="Exact model identifier on your local server")
    p.add_argument("output", type=Path, help="New JSONL file for 160 replies")
    p.add_argument("--port", type=int, required=True)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue a partial local output after verifying the model and prompt keys",
    )
