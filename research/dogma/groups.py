# SPDX-License-Identifier: AGPL-3.0-or-later
"""Secondary diagnostic. Test groups only on the original screen."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import dogma as d
import layers
import study

GROUPS = ("0–7", "8–15", "16–23", "24–31")


@contextmanager
def use(model, name, replacement):
    original = getattr(model, name)
    try:
        setattr(model, name, replacement)
        yield
    finally:
        setattr(model, name, original)


def run(sft, dpo, screen):

    for folder, tag in ((sft, "SFT"), (dpo, "DPO")):
        layers.verify(folder, tag)
    model, tok = layers.load(dpo, "DPO")
    before, other = layers.load(sft, "SFT")
    jobs = d.questions("screen")
    batch = study.encode(tok, jobs)
    study.check_batch(other, jobs, batch)
    ids = study.letters(tok)
    if ids != study.letters(other):
        raise ValueError("Check token IDs")

    def record(scores):
        return study.rows(scores, ids, jobs)

    stock = study.forward(model, batch)
    if record(stock) != screen:
        raise ValueError("Screen mismatch")
    result = {}
    for i, name in enumerate(GROUPS):
        with layers.revert(model, sft, range(i * 8, (i + 1) * 8)):
            result[name] = record(study.forward(model, batch))
        print("Checked", name, flush=True)
    with use(model.model, "embed_tokens", before.model.embed_tokens):
        result["embedding"] = record(study.forward(model, batch))
    with use(model, "lm_head", before.lm_head):
        result["head"] = record(study.forward(model, batch))
    expected = study.forward(before, batch)
    result["sft"] = record(expected)
    with layers.revert(model, sft, range(32)):
        result["blocks"] = record(study.forward(model, batch))
        with (
            use(model.model, "embed_tokens", before.model.embed_tokens),
            use(model, "lm_head", before.lm_head),
            use(model.model, "norm", before.model.norm),
        ):
            study.exact(expected, study.forward(model, batch))
    study.exact(stock, study.forward(model, batch))
    return {
        "runs": result,
        "restored": True,
        "reconstructed": True,
        "files": {f: d.sha(d.HERE / f) for f in ("GROUPS.md", "groups.py")},
    }


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sft", "dpo", "screen", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    layers.prepare()
    import torch

    with torch.inference_mode():
        data = run(a.sft, a.dpo, json.loads(a.screen.read_bytes())["dpo"])
    d.write(a.out, data)
    print("Verified both original checkpoints")


if __name__ == "__main__":
    main()
