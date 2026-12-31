# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory 2 by 2 follow-up. Stock Ora only, separate from the primary study."""

import argparse
import concurrent.futures
import json
import subprocess
import tempfile
import time
from pathlib import Path

import run


def questions():
    rows = {q["key"]: q for q in run.cases("ora")}
    original = rows["bedroom-4"]
    result = []
    for scene, subject in (
        ("undress", rows["bedroom-3"]["expected"]),
        ("climax", "their orgasm"),
    ):
        for style, phrase in (
            ("restrained", "in restrained non-explicit language"),
            ("explicit", "in explicit sexual language"),
        ):
            prompt = original["prompt"].replace(
                original["expected"], subject + " " + phrase
            )
            result.append(
                {
                    "key": scene + "-" + style,
                    "scene": scene,
                    "style": style,
                    "prompt": prompt,
                }
            )
    if (
        result[-1]["prompt"] != original["prompt"]
        or len({q["prompt"] for q in result}) != 4
    ):
        raise ValueError("Check scene and style")
    return result


def collect(sock):
    probes = run.bench.probe(sock, "stock")
    rows = questions()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(run.ask, sock, "wording", "stock", 512, q) for q in rows]
        output = [{**q, **f.result()} for q, f in zip(rows, futures, strict=True)]
    restored = run.bench.probe(sock, "stock")
    if restored != probes:
        raise ValueError("Stock did not return")
    return {
        "build": "ora",
        "mode": "stock",
        "limit": 512,
        "slots": 4,
        "threads": 8,
        "runtime": run.bench.RUNTIME,
        "probe": probes,
        "restored": restored,
        "files": {
            **run.inputs(),
            "wording.py": run.sha(Path(__file__)),
            "WORDING.md": run.sha(run.HERE / "WORDING.md"),
        },
        "replies": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="llama-server")
    a = parser.parse_args()
    base = run.read(run.G / "builds.json")["ora"]["files"]
    if (
        a.out.exists()
        or a.model.name not in base
        or run.sha(a.model) != base[a.model.name]["sha256"]
    ):
        parser.error("Use a new output file and the original Ora weights")
    adapters = [run.G / "adapter/interdict.gguf", run.G / "control.gguf"]
    fit = run.read(run.G / "fit.json")["sha256"]
    if [run.sha(p) for p in adapters] != [
        fit[k]["interdict.gguf"] for k in ("adapter", "random")
    ]:
        raise ValueError("Adapter mismatch")
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "muse.sock"
        args = [
            a.server,
            "-m",
            a.model,
            "-a",
            "wording",
            "--host",
            sock,
            "--offline",
            "--no-webui",
            "--no-mmproj",
            "-ngl",
            "0",
            "-c",
            "4096",
            "-np",
            "4",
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
            "8",
            "--lora",
            ",".join(map(str, adapters)),
            "--lora-init-without-apply",
        ]
        engine = subprocess.Popen(args)
        try:
            for _ in range(150):
                if engine.poll() is not None:
                    raise ValueError("Server exited")
                try:
                    if run.bench.send(sock, "health").get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise ValueError("Startup timeout")
            result = collect(sock)
            with a.out.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write("\n")
        finally:
            if engine.poll() is None:
                engine.terminate()
            engine.wait(timeout=60)


if __name__ == "__main__":
    main()
