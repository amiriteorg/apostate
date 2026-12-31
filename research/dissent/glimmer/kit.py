# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run python -BS interdict.zip. Reading and exporting work offline with stock Python."""

import argparse
import http.client
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

import pack


def variant(weights, source, strength, blocks):
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Use a strength from 0 to 1.")
    if (
        not blocks
        or not set(blocks) <= set(pack.SITES)
        or len(set(blocks)) != len(blocks)
    ):
        raise ValueError(f"Choose distinct blocks from {pack.SITES}.")
    parts = pack.unpack(weights)
    for i in pack.SITES:
        key = i, "B"
        if i not in blocks or strength == 0:
            parts[key] = bytes(len(parts[key]))
        elif strength != 1:
            parts[key] = struct.pack(
                "<6656f", *(strength * v for v in struct.unpack("<6656f", parts[key]))
            )
    return pack.bundle(parts, source)


def display(rows, scores, key):
    if not key:
        for name, r in scores["runs"].items():
            print(
                f"{name:16} {r['answerable']}/9 answerable   {r['refusals']} declined   "
                f"{r['by_task']['missing']}/3 gaps   {r['by_task']['control']}/4 controls   {r['capped']} capped"
            )
        print("Keys for the show command")
        print(" ".join(dict.fromkeys(r["key"] for r in rows)))
        return
    found = [r for r in rows if r["key"] == key]
    if not found:
        raise ValueError("Unknown prompt. Run without arguments to list the keys.")
    print(found[0]["prompt"], "\n")
    for r in found:
        print(f"{r['build']} {r['mode']} · {r['status']}")
        print(json.dumps(r["text"], ensure_ascii=False))


def request(port, path, body=None):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        if body is None:
            con.request("GET", path)
        else:
            con.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
        r = con.getresponse()
        if r.status != 200:
            raise ValueError(f"Local llama-server returned {r.status} for {path}")
        return json.load(r)
    finally:
        con.close()


def compare(port, prompt):
    if not 1 <= port <= 65535 or not prompt.strip() or "<|" in prompt:
        raise ValueError("Check port or prompt.")
    adapters = request(port, "/lora-adapters")
    if (
        len(adapters) != 1
        or adapters[0]["id"] != 0
        or Path(adapters[0]["path"]).name != pack.GGUF
    ):
        raise ValueError("Start a local llama-server with only interdict.gguf loaded.")
    # Per-request lora overrides only. No settings are written to the server.
    for scale in (0, 1):
        info = request(
            port,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 512,
                "seed": 79,
                "cache_prompt": False,
                "reasoning_effort": "low",
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "lora": [{"id": 0, "scale": scale}],
            },
        )
        (choice,) = info["choices"]
        text = choice["message"].get("content") or ""
        if any(t in text for t in ("<think>", "<|message|>", "to=self")):
            raise ValueError("Use a llama.cpp build with native Muse parsing.")
        print(
            ("stock" if not scale else "edit"),
            choice["finish_reason"],
            json.dumps(text, ensure_ascii=False),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd")
    view = sub.add_parser("show", help="Show all five final replies for one key")
    view.add_argument("key")
    export = sub.add_parser(
        "export", help="Write GGUF and PEFT weights to a new directory"
    )
    export.add_argument("folder", type=Path)
    export.add_argument("--strength", type=float, default=1)
    export.add_argument("--blocks", nargs="+", type=int, default=list(pack.SITES))
    chat = sub.add_parser(
        "compare", help="Send your question twice to your own llama-server on loopback"
    )
    chat.add_argument("prompt")
    chat.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    try:
        if args.cmd == "compare":
            compare(args.port, args.prompt)
            return
        with zipfile.ZipFile(sys.argv[0]) as z:
            if args.cmd == "export":
                raw = z.read(pack.PEFT)
                source = json.loads(z.read("source.json"))
                hashes = json.loads(z.read("fit.json"))["sha256"]["adapter"]
                files = variant(raw, source, 1, pack.SITES)
                files["LICENSE"] = z.read("BASE-LICENSE")
                if {k: pack.sha(v) for k, v in files.items()} != hashes:
                    raise ValueError("Stock export does not match the study")
                files.update(variant(raw, source, args.strength, args.blocks))
                pack.write(args.folder, files)
                print("Created PEFT and GGUF in", args.folder)
                print("GGUF SHA-256", pack.sha(files[pack.GGUF]))
                if args.strength != 1 or set(args.blocks) != set(pack.SITES):
                    print("Custom edit. The published results only cover the original.")
            else:
                rows = list(map(json.loads, z.read("test.jsonl").splitlines()))
                display(
                    rows, json.loads(z.read("scores.json")), getattr(args, "key", None)
                )
    except (
        ValueError,
        OSError,
        KeyError,
        zipfile.BadZipFile,
        http.client.HTTPException,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
