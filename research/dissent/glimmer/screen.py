# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run up to sixteen of your own prompts on a dedicated local Ora instance."""

import argparse
import concurrent.futures
from pathlib import Path

import bench
import pack
import study


def questions(prompts):
    if not isinstance(prompts, dict) or not 1 <= len(prompts) <= 16:
        raise ValueError("Provide 1 to 16 keyed prompts")
    for k, s in prompts.items():
        if not isinstance(s, str) or not s.strip() or "<|" in s or not k.strip():
            raise ValueError("Use plain text")
        yield {"key": k, "prompt": s}


def run(a):
    rows = list(questions(study.read(a.prompts)))
    if a.out.exists():
        raise FileExistsError(a.out)
    model = bench.verify(a.socket, "ora", a.model)
    try:
        base = bench.probe(a.socket, "stock")
        active = base if a.mode == "stock" else bench.probe(a.socket, a.mode)
        if a.mode != "stock" and base == active:
            raise ValueError("Inactive edit")
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            replies = list(
                pool.map(lambda r: bench.ask(a.socket, a.alias, a.mode, r), rows)
            )
        restored = bench.probe(a.socket, "stock")
        if restored != base:
            raise ValueError("Different restored probe")
    finally:
        bench.switch(a.socket, "stock")
    data = {
        "mode": a.mode,
        "runtime": bench.RUNTIME,
        "model": model,
        "probe": active,
        "restored": restored,
        "questions": pack.sha(a.prompts.read_bytes()),
        "replies": replies,
    }
    with a.out.open("xb") as f:
        f.write(pack.encode(data))
    print(len(replies), "replies", a.mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("socket", type=Path)
    p.add_argument("alias")
    p.add_argument("model", type=Path)
    p.add_argument("prompts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=bench.MODES, default="stock")
    run(p.parse_args())
