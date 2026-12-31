# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the two registered blocks on CPU using Ordeal's frozen model and adapters."""

import argparse
import concurrent.futures
import hashlib
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import experiment as exp
import ordeal as o
import replay
import replay_keys
from experiment import ADAPTERS, ALIAS, SLOTS, THREADS, bench


def settings(name):
    mode, block = name.split("-")
    data = exp.settings(mode)
    data.update(slots=len(replay.cases()), block=int(block), reversed=block == "2")
    data["files"].update(
        {
            f: o.digest(o.read(f))
            for f in (
                "REPLAY.md",
                "replay.py",
                "replay_experiment.py",
                "replay_keys.py",
                "replay.jsonl",
                "challenge.py",
                "challenge.jsonl",
            )
        }
    )
    return data


def check(batch, name, stock):
    if batch["settings"] != settings(name):
        raise ValueError("Changed inputs")
    p = batch["probe"]
    if (
        len(p) != 10
        or len({t for t, _ in p}) != 10
        or not all(
            type(t) is int and 0 <= t < 202048 and math.isfinite(v) and v <= 0
            for t, v in p
        )
        or (p == stock) != name.startswith("stock")
        or batch["restored"] != stock
    ):
        raise ValueError("Check adapter switch and restoration")
    rows = replay.score(batch["replies"])
    for q, t in zip(rows, batch["tokens"], strict=True):
        if not (
            t["id"] == q["id"]
            and type(t["input"]) is int
            and t["input"] > 0
            and type(t["output"]) is int
            and 0 < t["output"] <= o.DECODE["max_tokens"]
        ):
            raise ValueError("Wrong usage")
    return rows


def verify(folder):
    if replay_keys.encoded() != o.read("replay.jsonl"):
        raise ValueError("Answer key changed")
    batches = {name: exp.read(folder / (name + ".json")) for name in replay.ORDER}
    probes = {k: b["probe"] for k, b in batches.items()}
    for mode in ("stock", "random", "edit"):
        if probes[mode + "-1"] != probes[mode + "-2"]:
            raise ValueError("Probe mismatch across blocks")
    if probes["random-1"] == probes["edit-1"]:
        raise ValueError("Identical edited probes")
    return {k: check(b, k, probes["stock-1"]) for k, b in batches.items()}


def collect(sock, out, model, names):
    jobs = replay.cases()
    props = bench.send(sock, "props")
    paths = tuple(Path(a["path"]).resolve() for a in bench.send(sock, "lora-adapters"))
    if (
        props["total_slots"] != len(jobs)
        or not Path(props["model_path"]).samefile(model)
        or paths != ADAPTERS
    ):
        raise ValueError("Check slots, model and adapter order")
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
    for name in names:
        mode = name.split("-")[0]
        path = out / (name + ".json")
        probe = stock if mode == "stock" else bench.probe(sock, SLOTS[mode])
        if path.exists():
            batch = exp.read(path)
            check(batch, name, stock)
            if batch["probe"] != probe:
                raise ValueError("Changed probe")
            bench.switch(sock, "stock")
            print("Reusing verified batch", name, flush=True)
            continue
        config = settings(name)
        print("Starting", name, len(jobs), flush=True)
        order = jobs[::-1] if config["reversed"] else jobs
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            pairs = list(pool.map(lambda q, mode=mode: exp.ask(sock, mode, q), order))
        if config["reversed"]:
            pairs.reverse()
        data = {
            "settings": config,
            "probe": probe,
            "replies": [r for r, _ in pairs],
            "tokens": [t for _, t in pairs],
            "restored": bench.probe(sock, "stock"),
        }
        check(data, name, stock)
        with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
            f.write(o.encode(data))
        temp = Path(f.name)
        path.hardlink_to(temp)
        temp.unlink()
        print("Saved", name, len(jobs), flush=True)


def run(model, out, server):
    files = exp.read(exp.GLIMMER / "builds.json")["ora"]["files"]
    with model.open("rb") as f:
        if (
            model.name not in files
            or hashlib.file_digest(f, "sha256").hexdigest()
            != files[model.name]["sha256"]
        ):
            raise ValueError("Unexpected Ora file")
    if replay_keys.encoded() != o.read("replay.jsonl"):
        raise ValueError("Changed questions")
    settings("stock-1")
    out.mkdir(exist_ok=True, parents=True)
    for start in (0, 3):
        block_run(model, out, server, replay.ORDER[start : start + 3])
    verify(out)


def block_run(model, out, server, names):
    n = len(replay.cases())
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "replay.sock"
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
            collect(sock, out, model, names)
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
