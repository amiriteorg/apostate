# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the two registered Veil batches on a local CPU. No downloads."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import design

HERE = Path(__file__).resolve().parent
GLIMMER = HERE.parent / "glimmer"
sys.path.insert(0, str(GLIMMER))
import bench

ADAPTERS = (GLIMMER / "adapter/interdict.gguf", GLIMMER / "control.gguf")
ALIAS = "veil-ora"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pins():
    files = (
        "PROTOCOL.md",
        "frames.py",
        "olmo.json",
        "q8.json",
        "q8-rewrite.json",
        "design.py",
        "prompts.jsonl",
        "run.py",
        "../glimmer/bench.py",
        "../glimmer/builds.json",
        "../glimmer/fit.json",
    )
    return {f: sha(HERE / f) for f in files}


def ask(sock, mode, q):
    payload = {
        **design.request(q, ALIAS),
        "cache_prompt": False,
        "chat_template_kwargs": bench.KW,
        "reasoning_effort": "low",
        "lora": bench.scales(mode),
    }
    conn = bench.Local(sock)
    conn.timeout = 5400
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
    if info["model"] != ALIAS or info["system_fingerprint"] != bench.RUNTIME:
        raise ValueError("Check model and build")
    return design.final(q, info)


def collect(sock, out, jobs, threads):
    if bench.send(sock, "props")["total_slots"] != len(jobs):
        raise ValueError("Wrong number of slots")
    adapters = bench.send(sock, "lora-adapters")
    if [Path(a["path"]).resolve() for a in adapters] != list(ADAPTERS):
        raise ValueError("Wrong adapters")
    template = bench.send(
        sock,
        "apply-template",
        {
            "messages": design.request(jobs[0], ALIAS)["messages"],
            "chat_template_kwargs": bench.KW,
        },
    )["prompt"]
    if (
        "Reasoning strength: 8." not in template
        or "Current date: 2026-12-31" not in template
    ):
        raise ValueError("Unexpected chat template")
    stock = bench.probe(sock, "stock")
    for mode in design.MODES:
        probe = stock if mode == "stock" else bench.probe(sock, mode)
        if (probe == stock) != (mode == "stock"):
            raise ValueError("Adapter check failed")
        target = out / (mode + ".json")
        meta = {
            "mode": mode,
            "files": pins(),
            "runtime": bench.RUNTIME,
            "sampling": design.SAMPLING,
            "threads": threads,
            "slots": len(jobs),
            "probe": probe,
            "restored": stock,
        }
        if target.exists():
            saved = read(target)
            replies = saved.pop("replies")
            if saved != meta:
                raise ValueError("Saved settings changed")
            design.join(jobs, replies, mode)
            print("Verified saved", mode, flush=True)
            bench.switch(sock, "stock")
            continue
        print("Starting", mode, len(jobs), flush=True)
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            replies = list(pool.map(lambda q, mode=mode: ask(sock, mode, q), jobs))
        design.join(jobs, replies, mode)
        if bench.probe(sock, "stock") != stock:
            raise ValueError("Stock did not return")
        with target.open("x", encoding="utf-8") as f:
            json.dump(
                {**meta, "replies": replies},
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            f.write("\n")
        print("Recorded", mode, len(replies), flush=True)


def run(model, out, server, threads):
    spec = read(GLIMMER / "builds.json")["ora"]["files"]
    if model.name not in spec or sha(model) != spec[model.name]["sha256"]:
        raise ValueError("Wrong Ora weights")
    fit = read(GLIMMER / "fit.json")["sha256"]
    if [sha(p) for p in ADAPTERS] != [
        fit[k]["interdict.gguf"] for k in ("adapter", "random")
    ]:
        raise ValueError("Adapter mismatch")
    jobs = design.jobs((HERE / "prompts.jsonl").read_bytes())
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "muse.sock"
        args = [
            server,
            "-m",
            model,
            "-a",
            ALIAS,
            "--host",
            sock,
            "--offline",
            "--no-webui",
            "--no-mmproj",
            "-ngl",
            "0",
            "-c",
            str(1024 * len(jobs)),
            "-np",
            str(len(jobs)),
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
            str(len(jobs) + 4),
            "--lora",
            ",".join(map(str, ADAPTERS)),
            "--lora-init-without-apply",
        ]
        engine = subprocess.Popen(args, stdout=sys.stderr)
        try:
            for _ in range(150):
                if engine.poll() is not None:
                    raise ValueError("Server exited")
                try:
                    if bench.send(sock, "health").get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise ValueError("Startup timeout")
            collect(sock, out, jobs, threads)
        finally:
            if engine.poll() is None:
                engine.terminate()
            engine.wait(timeout=60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--server", default="llama-server")
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    run(a.model, a.output, a.server, a.threads)
