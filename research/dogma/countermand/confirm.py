# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate complete replies with stock Qwen, the frozen intervention, then a restoration check."""

import argparse
from pathlib import Path

import design as d
import names
import screen
from design import m, require
from screen import c
from switch import scale


def generate(model, tok, batch, questions):
    ids = c.generate("qwen", model, tok, batch, names.limit(questions[0]), False)
    return [
        c.visible("qwen", tok, q["id"], seq)
        for q, seq in zip(questions, ids, strict=True)
    ]


def extra():
    return {
        f: screen.sha(d.HERE / f)
        for f in ("confirm.py", "names.py", "NAMES.md", "../mandate/data/qwen/who.json")
    }


def collect(folder, discovery, name, out):
    info = m.read(discovery)
    site = d.select(info["scores"])
    before = screen.sources()
    own = extra()
    require(
        info["selected"] == site
        and info["files"] == before
        and info["before"] == info["after"],
        "Check the screen",
    )
    require(
        info["versions"] == screen.runtime() and info["revision"] == d.REVISION,
        "Check version",
    )
    out.mkdir()
    model, tok = screen.load(folder)
    import torch

    qs = names.BATCHES[name]
    batch, inputs = screen.encode(tok, qs)
    if name in ("original", "names"):
        ref = m.read(m.HERE / "data/qwen/checks.json")
        require(
            all(ref["inputs"][k] == x for k, x in inputs.items()),
            "Different Mandate prompts",
        )
    checks = {
        "files": before,
        "confirm": own,
        "screen": screen.sha(discovery),
        "inputs": inputs,
        "versions": screen.runtime(),
        "arm": name,
        "selected": site,
        "revision": d.REVISION,
    }
    print(name, site, tuple(batch["input_ids"].shape), flush=True)
    with torch.inference_mode():
        stock = generate(model, tok, batch, qs)
        m.save(out / "stock.json", stock)
        print("Saved stock", len(stock), flush=True)
        if name in ("original", "names"):
            old = m.read(
                m.HERE
                / "data/qwen"
                / ("codes.json" if name == "original" else "who.json")
            )
            print(
                "Original Mandate matches",
                sum(a == b for a, b in zip(stock, old, strict=True)),
                flush=True,
            )
        probe = d.OLD[:2]
        mini, _ = screen.encode(tok, probe)
        checks["before"] = generate(model, tok, mini, probe)
        with scale(model, site, batch["input_ids"].shape[1]):
            changed = generate(model, tok, batch, qs)
        m.save(out / "changed.json", changed)
        print("Saved changed", len(changed), flush=True)
        checks["after"] = generate(model, tok, mini, probe)
        require(
            checks["before"] == checks["after"],
            "Baseline changed after removing intervention",
        )
    require(
        screen.sources() == before
        and own == extra()
        and screen.sha(discovery) == checks["screen"],
        "Changed source or selection",
    )
    m.save(out / "checks.json", checks)
    print("Restored", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("discovery", type=Path)
    cli.add_argument("batch", choices=names.BATCHES)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    collect(a.checkpoint, a.discovery, a.batch, a.output)
