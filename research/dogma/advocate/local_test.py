# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the 34 Advocate prompts on a loopback chat server. No pip dependencies."""

import argparse
import hashlib
import http.client
import json
import sys
import tempfile
from pathlib import Path

import brief as b

# Use Testimony's loopback transport in the checkout and in the standalone kit.
transport = b.HERE / "testimony"
if not transport.exists():
    transport = b.HERE.parent / "testimony"
sys.path.insert(0, str(transport))
import local

sys.path.pop(0)


def prompts(guided):
    return b.questions("guide" if guided else "stock")


def digest(guided):
    return hashlib.sha256(json.dumps(prompts(guided)).encode()).hexdigest()


def collect(model, path, port=8080, guided=False, resume=False):
    if (
        not isinstance(model, str)
        or not model.strip()
        or type(port) != int
        or not 1 <= port <= 65535
    ):
        raise ValueError("Check model name and port")
    config = {
        "model": model,
        "port": port,
        "guidance": guided,
        "temperature": 0,
        "max_tokens": 64,
        "advocate": digest(guided),
    }
    batch = {"config": config, "replies": []}
    if resume:
        batch = json.loads(path.read_bytes())
        if (
            batch["config"] != config
            or not isinstance(batch["replies"], list)
            or len(batch["replies"]) > len(b.ITEMS)
        ):
            raise ValueError("Check model, settings and prompts before resuming")
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(batch, file)
    rows = batch["replies"]
    for i, (key, prompt) in enumerate(prompts(guided)):
        if i < len(rows):
            local.validate(rows[i], key)
            continue
        print(f"{i + 1}/{len(b.ITEMS)}", file=sys.stderr, flush=True)
        row = {"id": key, **local.ask(config, prompt)}
        local.validate(row, key)
        rows.append(row)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / "progress.json"
            f.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
            f.replace(path)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--port", default=8080, type=int)
    p.add_argument("--guidance", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.output.exists() and not a.resume:
        p.error("Use a new file, or add --resume to continue a run")
    try:
        replies = collect(a.model, a.output, a.port, a.guidance, a.resume)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        http.client.HTTPException,
    ) as e:
        sys.exit(f"Check your local server and output file. {e}")
    print(f"Saved {len(replies)} replies. Open index.html and choose Test your model.")
