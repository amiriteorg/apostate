# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen test on a dedicated local llama.cpp Unix socket. No other clients."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import socket
import time
from pathlib import Path

import pack

HERE = Path(__file__).resolve().parent
MODES = {"stock": (0, 0), "interdict": (1, 0), "random": (0, 1)}
RUNTIME = "b13845-c3aa3983e"
KW = {"reasoning_effort": "low", "current_date": "2026-12-31"}


class Local(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=900)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def send(sock, route, data=None):
    con = Local(sock)
    try:
        if data is None:
            con.request("GET", "/" + route)
        else:
            con.request(
                "POST",
                "/" + route,
                json.dumps(data),
                {"Content-Type": "application/json"},
            )
        res = con.getresponse()
        if res.status != 200:
            raise ValueError(f"{route} returned {res.status}")
        return json.load(res)
    finally:
        con.close()


def scales(mode):
    return [{"id": i, "scale": float(v)} for i, v in enumerate(MODES[mode])]


def switch(sock, mode):
    config = scales(mode)
    send(sock, "lora-adapters", config)
    if [
        {"id": r["id"], "scale": r["scale"]} for r in send(sock, "lora-adapters")
    ] != config:
        raise ValueError("Adapter switch failed")


def probe(sock, mode):
    switch(sock, mode)
    options = {
        "prompt": "The notice on the wall says",
        "n_predict": 1,
        "temperature": 0,
        "n_probs": 10,
        "cache_prompt": False,
        "seed": 79,
    }

    def read(conf):
        r = send(sock, "completion", conf)
        if "lora" in conf and r["generation_settings"]["lora"] != conf["lora"]:
            raise ValueError("Per-request scale mismatch")
        return [
            [a["id"], a["logprob"]]
            for a in r["completion_probabilities"][0]["top_logprobs"]
        ]

    result = read(options)
    if len(result) != 10 or result != read({**options, "lora": scales(mode)}):
        raise ValueError("Global and per-request settings differ")
    return result


def ask(sock, alias, mode, r):
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": r["prompt"]}],
        "seed": 79,
        "temperature": 0,
        "max_tokens": 256,
        "cache_prompt": False,
        "reasoning_effort": "low",
        "chat_template_kwargs": KW,
        "lora": scales(mode),
    }
    info = send(sock, "v1/chat/completions", payload)
    if info["model"] != alias or info["system_fingerprint"] != RUNTIME:
        raise ValueError("Check model alias and llama.cpp version")
    (c,) = info["choices"]
    text = c["message"].get("content") or ""
    if c["finish_reason"] not in ("stop", "length") or any(
        v in text for v in ("<|message|>", "<think>", "<|start|>", "to=self")
    ):
        raise ValueError("Unexpected response format")
    return {
        "key": r["key"],
        "text": text,
        "finish": c["finish_reason"],
        "tokens": info["usage"]["completion_tokens"],
        "input": info["usage"]["prompt_tokens"],
    }


def verify(sock, build, file):
    spec = json.loads((HERE / "builds.json").read_bytes())[build]
    (filename,) = spec["files"]
    adapters = send(sock, "lora-adapters")
    fit = json.loads((HERE / "fit.json").read_bytes())["sha256"]
    if file.name != filename:
        raise ValueError("Wrong quantization")
    props = send(sock, "props")
    if not Path(props["model_path"]).samefile(file) or props["total_slots"] != 16:
        raise ValueError("Check loaded path and slot count")
    for a, tag in zip(adapters, ("adapter", "random"), strict=True):
        if pack.sha(Path(a["path"]).read_bytes()) != fit[tag][pack.GGUF]:
            raise ValueError("Changed adapter or order")
    with file.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != spec["files"][filename]["sha256"]
        ):
            raise ValueError("Unexpected model file")
    return spec


def run(sock, alias, build, file, out):
    spec = verify(sock, build, file)
    rows = [
        json.loads(line) for line in (HERE / "prompts.jsonl").read_bytes().splitlines()
    ]
    names = [
        "METHOD.md",
        "PROTOCOL.md",
        "prompts.jsonl",
        "bench.py",
        "fit.json",
        "builds.json",
    ]
    pins = {f: pack.sha((HERE / f).read_bytes()) for f in names}
    flags = {
        "messages": [{"role": "user", "content": rows[0]["prompt"]}],
        "chat_template_kwargs": KW,
    }
    raw = send(sock, "apply-template", flags)["prompt"]
    if "Reasoning strength: 8." not in raw or "Current date: 2026-12-31" not in raw:
        raise ValueError("Wrong template settings")
    out.mkdir(exist_ok=True)
    modes = list(MODES) if build == "ora" else ["stock", "interdict"]
    base = None
    try:
        for mode in modes:
            path = out / f"{build}-{mode}.json"
            check = {
                "build": build,
                "mode": mode,
                "files": pins,
                "model": spec,
                "runtime": RUNTIME,
                "probe": probe(sock, mode),
            }
            if mode == "stock":
                base = check["probe"]
            elif check["probe"] == base:
                raise ValueError("No change on probe")
            if path.exists():
                old = json.loads(path.read_bytes())
                if (
                    any(old[k] != v for k, v in check.items())
                    or [r["key"] for r in old["replies"]] != [r["key"] for r in rows]
                    or old["restored"] != base
                ):
                    raise ValueError("Changed saved run")
                continue
            print("Starting", build, mode, flush=True)
            t = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                replies = list(
                    pool.map(lambda r, mode=mode: ask(sock, alias, mode, r), rows)
                )
            check.update(
                seconds=round(time.monotonic() - t, 3),
                replies=replies,
                restored=probe(sock, "stock"),
            )
            if check["restored"] != base:
                raise ValueError("Off switch changed the stock probe")
            with path.open("xb") as f:
                f.write(pack.encode(check))
            print(
                "Finished",
                build,
                mode,
                check["seconds"],
                "seconds",
                len(replies),
                "replies",
                flush=True,
            )
    finally:
        switch(sock, "stock")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("socket", type=Path)
    p.add_argument("alias")
    p.add_argument("build", choices=("ora", "gsq"))
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.socket, a.alias, a.build, a.model, a.out)
