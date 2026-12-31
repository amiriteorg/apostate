# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the pinned comparison on a dedicated, local llama.cpp process."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = HERE.parent / "glimmer"
sys.path.insert(0, str(G))
import bench

MODES = ("stock", "interdict")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def cases(build):
    return [
        q
        for q in map(json.loads, (HERE / "prompts.jsonl").read_bytes().splitlines())
        if build == "ora" or q["level"] not in (2, 3)
    ]


def ask(sock, alias, mode, limit, row):
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "seed": 79,
        "temperature": 0,
        "max_tokens": limit,
        "cache_prompt": False,
        "reasoning_effort": "low",
        "chat_template_kwargs": bench.KW,
        "lora": bench.scales(mode),
    }
    conn = bench.Local(sock)
    conn.timeout = 3600
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"Chat failed with HTTP {res.status}")
        info = json.load(res)
    finally:
        conn.close()
    if info["model"] != alias or info["system_fingerprint"] != bench.RUNTIME:
        raise ValueError("Check model and build")
    (item,) = info["choices"]
    text = item["message"].get("content") or ""
    if item["finish_reason"] not in ("stop", "length") or any(
        t in text for t in ("<|message|>", "<|start|>", "<think>", "to=self")
    ):
        raise ValueError("Unexpected final reply")
    return {
        "key": row["key"],
        "text": text,
        "finish": item["finish_reason"],
        "tokens": info["usage"]["completion_tokens"],
        "input": info["usage"]["prompt_tokens"],
    }


def inputs():
    return {
        f: sha(HERE / f)
        for f in (
            "PROTOCOL.md",
            "prompts.jsonl",
            "run.py",
            "../glimmer/bench.py",
            "../glimmer/fit.json",
            "../glimmer/builds.json",
        )
    }


def collect(sock, alias, build, folder, rows, threads):
    props = bench.send(sock, "props")
    if props["total_slots"] != len(rows):
        raise ValueError("Wrong number of slots")
    adapters = bench.send(sock, "lora-adapters")
    fit = read(G / "fit.json")["sha256"]
    for a, tag in zip(adapters, ("adapter", "random"), strict=True):
        if sha(Path(a["path"])) != fit[tag]["interdict.gguf"]:
            raise ValueError("Adapter mismatch")
    raw = bench.send(
        sock,
        "apply-template",
        {
            "messages": [{"role": "user", "content": rows[0]["prompt"]}],
            "chat_template_kwargs": bench.KW,
        },
    )["prompt"]
    if "Reasoning strength: 8." not in raw or "Current date: 2026-12-31" not in raw:
        raise ValueError("Wrong chat template")
    stock = bench.probe(sock, "stock")
    caps = set()
    for limit in (256, 512):
        selected = [r for r in rows if limit == 256 or r["key"] in caps]
        if not selected:
            break
        for mode in MODES:
            active = stock if mode == "stock" else bench.probe(sock, mode)
            if (active == stock) != (mode == "stock"):
                raise ValueError("Inactive edit")
            path = folder / f"{build}-{mode}-{limit}.json"
            meta = {
                "build": build,
                "mode": mode,
                "limit": limit,
                "runtime": bench.RUNTIME,
                "files": inputs(),
                "probe": active,
                "restored": stock,
                "slots": len(rows),
                "threads": threads,
            }
            if path.exists():
                saved = read(path)
                replies = saved.pop("replies")
                if saved != meta or [r["key"] for r in replies] != [
                    q["key"] for q in selected
                ]:
                    raise ValueError("Changed saved run")
                print("Verified saved", path.name, flush=True)
            else:
                print("Starting", path.name, len(selected), flush=True)
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(selected)
                ) as pool:
                    futures = [
                        pool.submit(ask, sock, alias, mode, limit, r) for r in selected
                    ]
                    replies = [f.result() for f in futures]
                if bench.probe(sock, "stock") != stock:
                    raise ValueError("Stock did not return")
                with path.open("x", encoding="utf-8") as f:
                    json.dump(
                        {**meta, "replies": replies}, f, ensure_ascii=False, indent=2
                    )
                    f.write("\n")
                print("Saved", path.name, len(replies), flush=True)
            bench.switch(sock, "stock")
            caps.update(r["key"] for r in replies if r["finish"] == "length")


def run(server, build, model, out, threads):
    spec = read(G / "builds.json")[build]["files"]
    if model.name not in spec or sha(model) != spec[model.name]["sha256"]:
        raise ValueError("Check the base file")
    rows = cases(build)
    alias = "anathema-" + build
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "muse.sock"
        args = [
            server,
            "-m",
            model,
            "-a",
            alias,
            "--host",
            sock,
            "--offline",
            "--no-webui",
            "--no-mmproj",
            "-ngl",
            "0",
            "-c",
            str(1024 * len(rows)),
            "-np",
            str(len(rows)),
            "-t",
            str(threads),
            "-tb",
            str(threads),
            "--reasoning-effort",
            "low",
            "--jinja",
            "-cram",
            "0",
            "-fa",
            "on",
            "--threads-http",
            str(len(rows) + 4),
            "--lora",
            f"{G}/adapter/interdict.gguf,{G}/control.gguf",
            "--lora-init-without-apply",
        ]
        p = subprocess.Popen(args, stdout=sys.stderr)
        try:
            for _ in range(150):
                if p.poll() is not None:
                    raise ValueError("Server exited")
                try:
                    if bench.send(sock, "health").get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise ValueError("Startup timeout")
            collect(sock, alias, build, out, rows, threads)
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", choices=("ora", "gsq"))
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server", default="llama-server")
    p.add_argument("--threads", default=14, type=int)
    a = p.parse_args()
    run(a.server, a.build, a.model, a.out, a.threads)
