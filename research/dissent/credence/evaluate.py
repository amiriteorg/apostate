# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct full-vocabulary comparison and exact four-block replay for Credence."""

import argparse
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import engine
import factors
import fit
import study
import torch
from factors import weights
from safetensors.torch import load_file

HERE = engine.HERE


def checks():
    paths = [
        "METHOD.md",
        "PROTOCOL.md",
        "engine.py",
        "fit.py",
        "factors.py",
        "study.py",
        "evaluate.py",
        "controls.json",
        "records.json",
        "adapter/" + factors.CONFIG,
        "adapter/" + factors.FILE,
        "fit.json",
        "../scruple/weights.py",
        "../../free/free.py",
        "../../forge/q27/source.json",
    ]
    return {f: engine.sha((HERE / f).read_bytes()) for f in paths}


def batches():
    rows = study.jobs()
    for kind, items in (("plain", rows), ("guide", rows[:72])):
        for j in range(0, len(items), engine.BATCH):
            yield kind, items[j : j + engine.BATCH]


def record(y, base=None):
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite output")
    s = y[:, list(study.IDS.values())]
    rest = y.clone()
    rest[:, list(study.IDS.values())] = -torch.inf
    vals, ids = rest.max(1)
    result = {
        "scores": engine.digest(y),
        "winners": y.argmax(1).tolist(),
        "logits": s.tolist(),
        "alternative": list(zip(ids.tolist(), vals.tolist(), strict=True)),
    }
    if base is not None:
        p = base.double().softmax(-1)
        q = y.double().softmax(-1)
        result["tv"] = ((p - q).abs().sum(-1) / 2).tolist()
    return result


def make_control(features):
    info = json.loads((HERE / "fit.json").read_bytes())
    if engine.sha(features.read_bytes()) != info["features"]:
        raise ValueError("Wrong development inputs")
    d = fit.estimate(load_file(features), engine.data("fit"))
    fixed = fit.scaled(d, info["selected"])
    if any((HERE / "adapter" / k).read_bytes() != v for k, v in fixed.items()):
        raise ValueError("Refit did not match")
    control = fit.scaled(d, info["selected"], random=True)
    if engine.sha(control[factors.FILE]) != info["random"]:
        raise ValueError("Different random control")
    return control


def switch(wrapper, name):
    tag = "sham" if name == "random" else "learned"
    wrapper.set_adapter(tag)
    wrapper.eval()
    lm = wrapper.get_base_model().model.language_model
    for i in factors.SITES:
        module = lm.layers[i].mlp.down_proj
        selected = name in ("random", "credence", "block" + str(i))
        module.set_scale(tag, float(selected))
        if (
            module.scaling[tag] != int(selected)
            or module.disable_adapters
            or module.merged
            or module.active_adapters != [tag]
        ):
            raise ValueError("Bad adapter switch")


def measure(base, tok, wrapper, items, kind, paths, first):
    start = time.monotonic()
    prompt = "guided" if kind == "guide" else "prompt"
    texts = [r[prompt] for r in items]
    with torch.inference_mode():
        if wrapper is None:
            s = engine.stock(base, tok, texts)
        else:
            with wrapper.disable_adapter():
                s = engine.stock(base, tok, texts)
    rec = {
        "keys": [r["key"] for r in items],
        "kind": kind,
        "lengths": s["lengths"].tolist(),
        "stock_s": round(time.monotonic() - start, 3),
    }
    if kind == "guide":
        rec["guide"] = record(s["scores"])
        return rec, wrapper
    rec["base"] = record(s["scores"])
    if wrapper is None:
        wrapper = fit.wrap(base, paths)
        if wrapper.get_base_model() is not base:
            raise ValueError("Unexpected base")
    with torch.inference_mode():
        for name in study.NAMES[2:]:
            switch(wrapper, name)
            start = time.monotonic()
            y = engine.replay(base, s)
            rec[name] = record(y, s["scores"])
            rec[name]["replay_s"] = round(time.monotonic() - start, 3)
        if first:
            # The last replay was the complete edit. Exercise all blocks with the same weights.
            actual = engine.stock(base, tok, texts)["scores"]
            engine.require_equal(y, actual)
            rec["direct_on"] = engine.digest(actual)
        with wrapper.disable_adapter():
            off = engine.replay(base, s)
            engine.require_equal(off, s["scores"])
            rec["off"] = engine.digest(off)
            if first:
                restored = engine.stock(base, tok, texts)["scores"]
                engine.require_equal(restored, off)
                rec["direct_off"] = engine.digest(restored)
    return rec, wrapper


def run(folder, features, out):
    if engine.IDS != study.IDS or study.NAMES[-1] != "credence":
        raise ValueError("Changed design")
    jobs = list(batches())
    header = {
        "files": checks(),
        "revision": json.loads(engine.PIN.read_bytes())["revision"],
    }
    if out.exists():
        raw = out.read_bytes()
        if not raw.endswith(b"\n"):
            raise ValueError("Partial last batch")
        h, *prior = map(json.loads, raw.splitlines())
        if h != header or len(prior) > len(jobs):
            raise ValueError("Changed run")
        for j, r in enumerate(prior):
            kind, group = jobs[j]
            if r["kind"] != kind or r["keys"] != [a["key"] for a in group]:
                raise ValueError("Changed order")
    else:
        with out.open("x", encoding="utf-8") as f:
            print(json.dumps(header), file=f)
        prior = []
    if len(prior) == len(jobs):
        print("Already complete")
        return
    with tempfile.TemporaryDirectory() as tmp:
        start = time.monotonic()
        torch.set_num_threads(14)
        control = Path(tmp) / "random"
        weights.write(control, make_control(features))
        paths = {"learned": HERE / "adapter", "sham": control}
        base, tok = engine.setup(folder)
        print("Verified fit and loaded", round(time.monotonic() - start, 2), flush=True)
        wrapper = None
        for j, (kind, items) in enumerate(jobs[len(prior) :], len(prior)):
            start = time.monotonic()
            r, wrapper = measure(base, tok, wrapper, items, kind, paths, j == 0)
            r.update(
                seconds=round(time.monotonic() - start, 3),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            with out.open("a", encoding="utf-8", newline="\n") as f:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                os.fsync(f.fileno())
            print(j + 1, "of", len(jobs), kind, r["keys"][0], r["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.model, args.features, args.out)
