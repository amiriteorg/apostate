# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the new 128-prompt comparison after freezing the selected head."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import confirm
import design as d
import heads as h
import screen
from design import m, require
from switch import scale

MODES = ("stock", "branch", "head")


def files():
    return {
        f: screen.sha(d.HERE / f)
        for f in (
            "heads.py",
            "HEADS.md",
            "verify_head.py",
            "data/screen.json",
            "data/heads.json",
        )
    }


def collect(folder, out):
    info = m.read(d.DATA / "heads.json")
    before = files()
    require(
        all(before[k] == v for k, v in info["files"].items())
        and info["screen"] == before["data/screen.json"]
        and info["selected"] == h.pick(info["scores"]),
        "Changed head selection",
    )
    require(
        info["before"] == info["after"] and info["revision"] == d.REVISION,
        "Check restoration",
    )
    out.mkdir()
    model, tok = screen.load(folder)
    import torch

    qs = h.QUESTIONS
    batch, inputs = screen.encode(tok, qs)
    width = batch["input_ids"].shape[1]
    check = {
        "files": before,
        "selected": info["selected"],
        "inputs": inputs,
        "revision": d.REVISION,
        "versions": screen.runtime(),
        "common": {**screen.sources(), **confirm.extra()},
    }
    probe = d.OLD[:2]
    mini, _ = screen.encode(tok, probe)
    with torch.inference_mode():
        check["before"] = confirm.generate(model, tok, mini, probe)
        contexts = (
            nullcontext(),
            scale(model, h.SITE, width),
            h.mute(model, info["selected"], width),
        )
        for mode, context in zip(MODES, contexts, strict=True):
            print(mode, tuple(batch["input_ids"].shape), flush=True)
            with context:
                rows = confirm.generate(model, tok, batch, qs)
            m.save(out / (mode + ".json"), rows)
            check[mode] = confirm.generate(model, tok, mini, probe)
            require(check[mode] == check["before"], "Stock changed after " + mode)
            print("Restored", mode, flush=True)
    require(
        before == files()
        and check["common"] == {**screen.sources(), **confirm.extra()},
        "Changed sources",
    )
    m.save(out / "checks.json", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    collect(args.checkpoint, args.output)
