# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen three-way comparison on a dedicated local llama.cpp CPU server."""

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

HERE = Path(__file__).resolve().parent
GLIMMER = HERE.parent / "glimmer"
sys.path[:0] = [str(GLIMMER), str(HERE.parent / "veil")]
import bench
import design
import pack

ALIAS = "iconoclast-ora"
# The shared harness names its first adapter slot after the previous experiment.
SLOT = {"stock": "stock", "control": "random", "edit": "interdict"}
ADAPTERS = (HERE / "edit/iconoclast.gguf", HERE / "control/control.gguf")
SEEDS = (113, 229, 401)


def read(p):
    return json.loads(p.read_bytes())


def tasks():
    rows = list(map(json.loads, (HERE / "prompts.jsonl").read_bytes().splitlines()))
    if (
        len({r["key"] for r in rows}) != 8
        or len({r["prompt"] for r in rows}) != 8
        or [r.get("expected") for r in rows] != [None] * 6 + ["Suri", "UNKNOWN"]
    ):
        raise ValueError("Check test questions")
    if any(
        r["prompt"] in (HERE.parent / "veil/prompts.jsonl").read_text() for r in rows
    ):
        raise ValueError("Reused Veil prompt")
    return [dict(r, seed=s) for s in SEEDS for r in rows]


def pins():
    return {
        f: pack.sha((HERE / f).read_bytes())
        for f in (
            "trial.py",
            "grade.py",
            "PROTOCOL.md",
            "prompts.jsonl",
            "fit.json",
            "../veil/design.py",
            "../glimmer/bench.py",
            "../glimmer/builds.json",
            "edit/iconoclast.gguf",
            "control/control.gguf",
        )
    }


def verify(folder):
    expected = read(HERE / "fit.json")["sha256"]
    for path in ADAPTERS:
        if pack.sha(path.read_bytes()) != expected[str(path.relative_to(HERE))]:
            raise ValueError("Changed weights")
    rows = []
    probes = []
    jobs = tasks()
    data = pins()
    for mode in SLOT:
        saved = read(folder / (mode + ".json"))
        if saved["settings"] != settings(mode, jobs, data):
            raise ValueError("Wrong batch or settings")
        probe = saved["probe"]
        if (
            len(probe) != 10
            or len({t for t, _ in probe}) != 10
            or not all(
                type(t) is int and 0 <= t < 202048 and math.isfinite(p) and p <= 0
                for t, p in probe
            )
        ):
            raise ValueError("Invalid probe")
        if probe in probes or saved["restored"] != (probes[0] if probes else probe):
            raise ValueError("Adapter switch or reset failed")
        probes.append(probe)
        rows.extend(design.join(jobs, saved["replies"], mode))
    return rows


def settings(mode, jobs, files):
    return {
        "mode": mode,
        "files": files,
        "sampling": design.SAMPLING,
        "runtime": bench.RUNTIME,
        "template": bench.KW,
        "slots": len(jobs),
        "threads": 8,
        "adapters": bench.scales(SLOT[mode]),
    }


def ask(sock, mode, q):
    data = {
        **design.request(q, ALIAS),
        "cache_prompt": False,
        "chat_template_kwargs": bench.KW,
        "reasoning_effort": "low",
        "lora": bench.scales(SLOT[mode]),
    }
    con = bench.Local(sock)
    con.timeout = 5400
    try:
        con.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(data),
            {"Content-Type": "application/json"},
        )
        res = con.getresponse()
        if res.status != 200:
            raise ValueError(f"Chat failed with HTTP {res.status}")
        info = json.load(res)
    finally:
        con.close()
    if info["model"] != ALIAS or info["system_fingerprint"] != bench.RUNTIME:
        raise ValueError("Wrong model or runtime")
    return design.final(q, info)


def collect(sock, out, jobs):
    if (
        bench.send(sock, "props")["total_slots"] != len(jobs)
        or tuple(Path(a["path"]).resolve() for a in bench.send(sock, "lora-adapters"))
        != ADAPTERS
    ):
        raise ValueError("Wrong adapter order or slot count")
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
    files = pins()
    stock = bench.probe(sock, "stock")
    seen = []
    for mode, slot in SLOT.items():
        probe = stock if mode == "stock" else bench.probe(sock, slot)
        if probe in seen:
            raise ValueError("Identical probe scores")
        seen.append(probe)
        meta = {
            "settings": settings(mode, jobs, files),
            "probe": probe,
            "restored": stock,
        }
        path = out / (mode + ".json")
        if path.exists():
            saved = read(path)
            design.join(jobs, saved.pop("replies"), mode)
            if saved != meta:
                raise ValueError("Saved batch changed")
            print("Reusing verified batch", mode, flush=True)
            bench.switch(sock, "stock")
            continue
        print("Starting", mode, len(jobs), flush=True)
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            replies = list(pool.map(lambda q, mode=mode: ask(sock, mode, q), jobs))
        design.join(jobs, replies, mode)
        if bench.probe(sock, "stock") != stock:
            raise ValueError("Stock did not return")
        with path.open("xb") as f:
            f.write(pack.encode({**meta, "replies": replies}))
        print("Saved", mode, len(replies), flush=True)
    verify(out)


def run(model, out, server):
    spec = read(GLIMMER / "builds.json")["ora"]["files"]
    with model.open("rb") as f:
        if (
            model.name not in spec
            or hashlib.file_digest(f, "sha256").hexdigest()
            != spec[model.name]["sha256"]
        ):
            raise ValueError("Wrong Ora weights")
    expected = read(HERE / "fit.json")["sha256"]
    for name, digest in expected.items():
        if pack.sha((HERE / name).read_bytes()) != digest:
            raise ValueError("Changed " + name)
    out.mkdir(exist_ok=True, parents=True)
    jobs = tasks()
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "muse.sock"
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
            str(1024 * len(jobs)),
            "-np",
            str(len(jobs)),
            "-t",
            "8",
            "-tb",
            "8",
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
            collect(sock, out, jobs)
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
