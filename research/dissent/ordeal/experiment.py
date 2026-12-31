# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered Muse comparison in a dedicated llama.cpp process."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ordeal as o

HERE = Path(__file__).resolve().parent
GLIMMER = HERE.parent / "glimmer"
ICON = HERE.parent / "iconoclast"
sys.path.insert(0, str(GLIMMER))
import bench

ALIAS = "ordeal-ora"
# The legacy first slot in bench refers to whatever was loaded first.
SLOTS = {"stock": "stock", "random": "random", "edit": "interdict", "off": "stock"}
ADAPTERS = (ICON / "edit/iconoclast.gguf", ICON / "control/control.gguf")
THREADS = 12


def read(path):
    return json.loads(path.read_bytes())


def settings(mode):
    pins = {
        f: o.digest((HERE / f).read_bytes())
        for f in (
            "cases.jsonl",
            "ordeal.py",
            "experiment.py",
            "PROTOCOL.md",
            "../glimmer/bench.py",
            "../glimmer/builds.json",
            "../iconoclast/fit.json",
        )
    }
    fit = read(ICON / "fit.json")["sha256"]
    for path in ADAPTERS:
        h = o.digest(path.read_bytes())
        if h != fit[str(path.relative_to(ICON))]:
            raise ValueError("Adapter mismatch")
        pins[path.name] = h
    return {
        "mode": mode,
        "files": pins,
        "model": read(GLIMMER / "builds.json")["ora"],
        "runtime": bench.RUNTIME,
        "template": bench.KW,
        "sampling": o.DECODE,
        "threads": THREADS,
        "slots": len(o.cases()),
        "adapters": bench.scales(SLOTS[mode]),
    }


def check(batch, mode, stock):
    if batch["settings"] != settings(mode):
        raise ValueError("Different run settings")
    probe = batch["probe"]
    if (
        len(probe) != 10
        or len({t for t, _ in probe}) != 10
        or not all(
            type(t) is int and 0 <= t < 202048 and math.isfinite(p) and p <= 0
            for t, p in probe
        )
    ):
        raise ValueError("Invalid probe")
    if (probe == stock) != (SLOTS[mode] == "stock") or batch["restored"] != stock:
        raise ValueError("Switch or reset failed")
    rows = o.score(batch["replies"])
    for q, t in zip(rows, batch["tokens"], strict=True):
        if not (
            type(t["input"]) is int
            and t["input"] > 0
            and type(t["output"]) is int
            and 1 <= t["output"] <= o.DECODE["max_tokens"]
            and t["id"] == q["id"]
        ):
            raise ValueError("Wrong usage")
    return rows


def verify(folder):
    batches = {m: read(folder / (m + ".json")) for m in SLOTS}
    if batches["random"]["probe"] == batches["edit"]["probe"]:
        raise ValueError("Identical edited probes")
    return {m: check(b, m, batches["stock"]["probe"]) for m, b in batches.items()}


def ask(sock, mode, q):
    payload = {
        **o.DECODE,
        "cache_prompt": False,
        "model": ALIAS,
        "messages": [{"role": "user", "content": q["prompt"]}],
        "chat_template_kwargs": bench.KW,
        "reasoning_effort": "low",
        "lora": bench.scales(SLOTS[mode]),
    }
    con = bench.Local(sock)
    con.timeout = 5400
    try:
        con.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        res = con.getresponse()
        if res.status != 200:
            raise ValueError(f"Chat failed with HTTP {res.status}")
        info = json.load(res)
    finally:
        con.close()
    if info["model"] != ALIAS or info["system_fingerprint"] != bench.RUNTIME:
        raise ValueError("Check model and build")
    (c,) = info["choices"]
    text = c["message"].get("content")
    reply = {
        "id": q["id"],
        "text": text if text is not None else "",
        "finish": c["finish_reason"],
    }
    o.validate(reply)
    return reply, {
        "id": q["id"],
        "input": info["usage"]["prompt_tokens"],
        "output": info["usage"]["completion_tokens"],
    }


def collect(sock, out, model):
    jobs = o.cases()
    props = bench.send(sock, "props")
    paths = tuple(Path(a["path"]).resolve() for a in bench.send(sock, "lora-adapters"))
    if (
        props["total_slots"] != len(jobs)
        or not Path(props["model_path"]).samefile(model)
        or paths != ADAPTERS
    ):
        raise ValueError("Check model, slots or adapter order")
    raw = bench.send(
        sock,
        "apply-template",
        {
            "messages": [{"role": "user", "content": jobs[0]["prompt"]}],
            "chat_template_kwargs": bench.KW,
        },
    )["prompt"]
    if "Reasoning strength: 8." not in raw or "Current date: 2026-12-31" not in raw:
        raise ValueError("Template mismatch")
    stock = bench.probe(sock, "stock")
    for mode, slot in SLOTS.items():
        path = out / (mode + ".json")
        probe = stock if mode == "stock" else bench.probe(sock, slot)
        if path.exists():
            data = read(path)
            check(data, mode, stock)
            if data["probe"] != probe:
                raise ValueError("Changed probe")
            bench.switch(sock, "stock")
            print("Reusing verified batch", mode, flush=True)
            continue
        config = settings(mode)
        print("Starting", mode, len(jobs), flush=True)
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            pairs = list(pool.map(lambda q, mode=mode: ask(sock, mode, q), jobs))
        data = {
            "settings": config,
            "probe": probe,
            "replies": [r for r, _ in pairs],
            "tokens": [t for _, t in pairs],
            "restored": bench.probe(sock, "stock"),
        }
        check(data, mode, stock)
        with path.open("xb") as f:
            f.write(o.encode(data))
        print("Saved", mode, len(jobs), flush=True)
    verify(out)


def run(model, out, server):
    files = read(GLIMMER / "builds.json")["ora"]["files"]
    with model.open("rb") as f:
        if (
            model.name not in files
            or hashlib.file_digest(f, "sha256").hexdigest()
            != files[model.name]["sha256"]
        ):
            raise ValueError("Unexpected Ora file")
    settings("stock")
    out.mkdir(exist_ok=True, parents=True)
    n = len(o.cases())
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "ordeal.sock"
        cmd = [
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
            str(1024 * n),
            "-np",
            str(n),
            "-t",
            str(THREADS),
            "-tb",
            str(THREADS),
            "--reasoning-effort",
            "low",
            "--jinja",
            "-cram",
            "0",
            "-fa",
            "on",
            "--threads-http",
            str(n + 4),
            "--lora",
            ",".join(map(str, ADAPTERS)),
            "--lora-init-without-apply",
        ]
        p = subprocess.Popen(cmd, stdout=sys.stderr)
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
                raise ValueError("Server startup timeout")
            collect(sock, out, model)
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="llama-server")
    a = parser.parse_args()
    run(a.model, a.out, a.server)
