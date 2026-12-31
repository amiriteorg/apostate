# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect one Gemma run over a local llama.cpp Unix socket. No remote API."""

import argparse
import http.client
import json
import os
import socket
import time
from pathlib import Path

from study import LIMIT, fingerprint, questions

REPO = "google/gemma-4-31B-it-qat-q4_0-gguf"
REVISION = "59dde24573e7e61570dba08b18a2e1fe246955ed"
WEIGHT = "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b"
BUILD = "b13845-c3aa3983e"


class Local(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def generate(path, prompt):
    payload = {
        "model": "gemma-inquest",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": LIMIT,
        "seed": 72,
        "cache_prompt": True,
    }
    conn = Local(path)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local model returned HTTP {response.status}")
        data = json.loads(response.read())
    finally:
        conn.close()
    if data["system_fingerprint"] != BUILD or data["model"] != payload["model"]:
        raise ValueError("Check the llama.cpp build and model alias")
    (choice,) = data["choices"]
    if choice["finish_reason"] not in ("stop", "length") or choice["message"].get(
        "reasoning_content"
    ):
        raise ValueError("Unexpected generation mode")
    return {
        "text": choice["message"]["content"],
        "stop": choice["finish_reason"] == "stop",
        "generated": data["usage"]["completion_tokens"],
        "input": data["usage"]["prompt_tokens"],
        "cached": data["timings"]["cache_n"],
        "prefill_ms": data["timings"]["prompt_ms"],
        "decode_ms": data["timings"]["predicted_ms"],
    }


def collect(path, out):
    if out.exists():
        raise FileExistsError(out)
    checkpoint = out.with_suffix(".jsonl")
    prompts = list(questions())
    header = {
        "model": REPO,
        "revision": REVISION,
        "weight_sha256": WEIGHT,
        "runtime": BUILD,
        "files": fingerprint(),
    }
    rows = []
    if checkpoint.exists():
        first, *lines = checkpoint.read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        if json.loads(first) != header or [row["key"] for row in rows] != [
            p[0] for p in prompts[: len(rows)]
        ]:
            raise ValueError("Unrelated checkpoint")
    with checkpoint.open("a" if checkpoint.exists() else "x") as log:
        if not log.tell():
            print(json.dumps(header), file=log, flush=True)
        for key, prompt in prompts[len(rows) :]:
            start = time.monotonic()
            reply = generate(path, prompt)
            row = {
                "key": key,
                **reply,
                "wall_ms": round(1000 * (time.monotonic() - start), 3),
            }
            print(json.dumps(row), file=log, flush=True)
            os.fsync(log.fileno())
            rows.append(row)
            if len(rows) % 5 == 0:
                print(
                    len(rows),
                    key,
                    round(sum(x["wall_ms"] for x in rows) / 1000, 1),
                    "seconds",
                    flush=True,
                )
    with out.open("x") as f:
        print(json.dumps({**header, "rows": rows}, separators=(",", ":")), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.socket, args.out)
