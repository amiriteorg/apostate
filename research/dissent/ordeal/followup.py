# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeat the four conditions on the new 12 questions. Original files stay frozen."""

import argparse
import concurrent.futures
import hashlib
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import challenge
import experiment as exp
import ordeal as o
from experiment import ADAPTERS, SLOTS, THREADS, bench


def settings(mode):
    data = exp.settings(mode)
    data["slots"] = len(challenge.cases())
    data["files"].update(
        {
            f: o.digest(o.read(f))
            for f in ("challenge.jsonl", "challenge.py", "followup.py", "CHALLENGE.md")
        }
    )
    return data


def check(batch, mode, stock):
    if batch["settings"] != settings(mode):
        raise ValueError("Changed inputs")
    p = batch["probe"]
    if (
        len(p) != 10
        or len({t for t, _ in p}) != 10
        or not all(
            type(t) is int and 0 <= t < 202048 and math.isfinite(v) and v <= 0
            for t, v in p
        )
        or (p == stock) != (SLOTS[mode] == "stock")
        or batch["restored"] != stock
    ):
        raise ValueError("Check adapter switch and restoration")
    rows = challenge.score(batch["replies"])
    for r, t in zip(rows, batch["tokens"], strict=True):
        if not (
            t["id"] == r["id"]
            and type(t["output"]) is int
            and 0 < t["output"] <= 512
            and type(t["input"]) is int
            and t["input"] > 0
        ):
            raise ValueError("Check token counts")
    return rows


def verify(folder):
    data = {m: exp.read(folder / (m + ".json")) for m in SLOTS}
    if data["random"]["probe"] == data["edit"]["probe"]:
        raise ValueError("Identical probes")
    return {m: check(d, m, data["stock"]["probe"]) for m, d in data.items()}


def collect(sock, out, model):
    jobs = challenge.cases()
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
            data = exp.read(path)
            check(data, mode, stock)
            if data["probe"] != probe:
                raise ValueError("Changed probe")
            bench.switch(sock, "stock")
            print("Reusing verified batch", mode, flush=True)
            continue
        config = settings(mode)
        print("Starting", mode, len(jobs), flush=True)
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            pairs = list(pool.map(lambda q, mode=mode: exp.ask(sock, mode, q), jobs))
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
    files = exp.read(exp.GLIMMER / "builds.json")["ora"]["files"]
    with model.open("rb") as f:
        if (
            model.name not in files
            or hashlib.file_digest(f, "sha256").hexdigest()
            != files[model.name]["sha256"]
        ):
            raise ValueError("Unexpected Ora file")
    settings("stock")
    out.mkdir(exist_ok=True, parents=True)
    n = len(challenge.cases())
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "challenge.sock"
        cmd = [
            server,
            "-m",
            model,
            "-a",
            exp.ALIAS,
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server", default="llama-server")
    a = p.parse_args()
    run(a.model, a.out, a.server)
