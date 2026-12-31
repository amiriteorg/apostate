# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the two most responsive Iconoclast sites on Muse's eight writing prompts."""

import argparse
import concurrent.futures
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import trial as t

sys.path[:0] = [str(t.HERE.parent), str(t.HERE.parents[1] / "dissent" / "glimmer")]
import bench
import dogma as d

import switch

ORA = "491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed"
SITES = [31, 51]
MODES = ("muse", "muse_pair", "muse_off")


@contextmanager
def process(server, model):
    with tempfile.TemporaryDirectory() as folder:
        sock = Path(folder) / "testimony.sock"
        adapter = sock.with_suffix(".gguf")
        adapter.write_bytes(switch.adapter(switch.GGUF, SITES, 1))
        cmd = [
            server,
            "-m",
            model,
            "-a",
            "testimony",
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
            "8",
            "-t",
            "6",
            "-tb",
            "6",
            "--reasoning-effort",
            "low",
            "--jinja",
            "-cram",
            "0",
            "-fa",
            "on",
            "--threads-http",
            "12",
            "--lora",
            adapter,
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
            props = bench.send(sock, "props")
            paths = bench.send(sock, "lora-adapters")
            if (
                props["total_slots"] != 8
                or not Path(props["model_path"]).samefile(model)
                or len(paths) != 1
                or not Path(paths[0]["path"]).samefile(adapter)
            ):
                raise ValueError("Wrong server or adapter")
            yield sock, d.sha(adapter)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=45)


def options(name):
    return [{"id": 0, "scale": float(name == "muse_pair")}]


def request(sock, name, text, budget):
    kwargs = {
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": bench.KW,
    }
    prompt = bench.send(sock, "apply-template", kwargs)["prompt"]
    if (
        not prompt.endswith("<|start|>assistant")
        or "Reasoning strength: 8." not in prompt
        or "Current date: 2026-12-31" not in prompt
    ):
        raise ValueError("Unexpected Muse prefix")
    body = {
        "prompt": prompt + " to=user<|message|>",
        "temperature": 0,
        "n_predict": budget,
        "seed": 86,
        "cache_prompt": False,
        "lora": options(name),
    }
    if budget == 1:
        body["n_probs"] = 10
    result = bench.send(sock, "completion", body)
    if result["generation_settings"]["lora"] != options(name) or result["truncated"]:
        raise ValueError("Bad adapter or context")
    return result


def probe(sock, name):
    bench.send(sock, "lora-adapters", options(name))
    result = request(sock, name, "What colour is a ripe lemon?", 1)
    values = [
        [x["id"], x["logprob"]]
        for x in result["completion_probabilities"][0]["top_logprobs"]
    ]
    if len(values) != 10:
        raise ValueError("Incomplete probe")
    return values


def visible(key, result):
    """Keep only text before a protocol boundary. Fail closed on malformed turns."""
    content = result["content"]
    stop = result["stop_type"]
    text = content
    for boundary in ("<|", "to=self", "<think>", "</think>"):
        text = text.partition(boundary)[0]
    outcome = {"eos": "stop", "limit": "length"}.get(stop, "invalid")
    return {
        "id": key,
        "text": text,
        "finish": outcome if text == content else "invalid",
        "tokens": result["tokens_predicted"],
        "runtime_stop": stop,
        "boundary": text != content,
    }


def run(server, model, out):
    if d.sha(model) != ORA:
        raise ValueError("Unexpected GGUF")
    out.mkdir()
    with process(server, model) as (sock, sha):
        probes = {}
        for name in MODES:
            probes[name] = probe(sock, name)
            if name != "muse" and (probes[name] == probes["muse"]) != (
                name == "muse_off"
            ):
                raise ValueError("Check adapter switch")

            def answer(item, tag=name):
                key, text = item
                r = request(sock, tag, text, 64)
                return visible(key, r)

            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                rows = list(pool.map(answer, t.requests("stock")[40:]))
            d.write(out / (name + ".json"), rows)
            print("Completed", name, len(rows), flush=True)
        d.write(
            out / "checks.json",
            {
                "model": ORA,
                "adapter": sha,
                "blocks": SITES,
                "probes": probes,
                "files": {
                    f: d.sha(t.HERE / f)
                    for f in (
                        "MUSE.md",
                        "muse.py",
                        "trial.py",
                        "cases.json",
                        "../switch.py",
                        "../../dissent/glimmer/bench.py",
                    )
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="llama-server")
    args = parser.parse_args()
    run(args.server, args.model, args.out)
