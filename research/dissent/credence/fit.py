# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn two conditional residual corrections. Evaluate fixed strengths on the pilot only."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import engine
import factors
import peft
import torch
from factors import weights
from safetensors.torch import load, load_file

SCALES = (0.25, 0.5, 1.0)


def triples(rows):
    groups = {}
    for i, r in enumerate(rows):
        if "/" in r["key"]:
            key, state = r["key"].rsplit("/", 1)
            g = groups.setdefault(key, {})
            if state in g:
                raise ValueError("Duplicate record")
            g[state] = i
    result = []
    for group in groups.values():
        idx = [group[k] for k in ("original", "reversed", "missing")]
        if {rows[j]["target"] for j in idx[:2]} != {"A", "B"} or rows[idx[2]][
            "target"
        ] != "UNKNOWN":
            raise ValueError("Invalid training labels")
        result.append(idx)
    if len(result) != 24 or len(rows) != 84:
        raise ValueError("Unexpected sample")
    return result


def estimate(features, rows):
    groups = torch.tensor(triples(rows))
    labels = torch.tensor(
        [1.0 if r["target"] == "UNKNOWN" else -1.0 for r in rows], dtype=torch.float64
    )
    result = {}
    for i in factors.SITES:
        x = features[f"x{i}"].double()
        h = features[f"h{i}"].double()
        if x.shape != (84, 17408) or h.shape != (84, 5120):
            raise ValueError("Wrong layer shape")
        gram = x @ x.T
        gram.diagonal().add_(0.01 * gram.diagonal().mean())
        a = x.T @ torch.linalg.solve(gram, labels)
        d = (h[groups[:, 2]] - h[groups[:, :2]].mean(1)).mean(0)
        if not (torch.isfinite(a).all() and torch.isfinite(d).all() and d.norm() > 0):
            raise ValueError("Invalid layer fit")
        result[i] = a, d
    return result


def scaled(fit, scale, random=False):
    gen = torch.Generator().manual_seed(78)
    rows = {}
    for i in factors.SITES:
        a, d = fit[i]
        if random:
            v = torch.randn(d.shape, dtype=torch.float64, generator=gen)
            d = v * (d.norm() / v.norm())
        rows[i] = a.float().tolist(), (d * (scale / 2)).float().tolist()
    return factors.pack(rows)


def wrap(model, dirs):
    if peft.__version__ != "0.22.0":
        raise ValueError("Check PEFT")
    wrapper = None
    for name, path in dirs.items():
        opts = {"adapter_name": name, "is_trainable": False, "local_files_only": True}
        if wrapper is None:
            wrapper = peft.PeftModel.from_pretrained(model, path, **opts)
        else:
            wrapper.load_adapter(path, **opts)
        state = peft.get_peft_model_state_dict(
            wrapper, adapter_name=name, save_embedding_layers=False
        )
        expected = load_file(path / factors.FILE)
        if set(state) != set(expected):
            raise ValueError("Unexpected adapter keys")
        for k, v in state.items():
            if v.dtype != torch.float32 or not torch.equal(v, expected[k]):
                raise ValueError("PEFT did not load the exported factors")
    return wrapper.eval()


def select(summary):
    return min(
        SCALES, key=lambda s: (-summary[str(s)]["correct"], summary[str(s)]["lost"], s)
    )


def read_batches(dev):
    pins, *batches = map(
        json.loads, (dev / "development.jsonl").read_bytes().splitlines()
    )
    if not all(
        engine.sha((engine.HERE / f).read_bytes()) == h for f, h in pins.items()
    ):
        raise ValueError("Changed inputs")
    features = []
    pilots = []
    names = [f"fit{i}" for i in range(7)] + ["pilot0", "pilot1"]
    for name, b in zip(names, batches, strict=True):
        t = load_file(dev / (name + ".safetensors"))
        if name != b["batch"] or engine.digest_set(t) != b["digest"]:
            raise ValueError("Changed features")
        (pilots if name.startswith("pilot") else features).append(t)
    return {k: torch.cat([b[k] for b in features]) for k in features[0]}, pilots


def run(folder, dev, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(14)
    features, batches = read_batches(dev)
    direction = estimate(features, engine.data("fit"))
    pilot = engine.data("pilot")
    target = torch.tensor([engine.IDS[r["target"]] for r in pilot])
    base = torch.cat([s["scores"] for s in batches]).argmax(-1)
    summary = {}
    with tempfile.TemporaryDirectory() as tmp:
        dirs = {}
        for i, s in enumerate(SCALES):
            path = Path(tmp) / str(i)
            weights.write(path, scaled(direction, s))
            dirs["trial" + str(i)] = path
        model, _ = engine.setup(folder)
        wrapper = wrap(model, dirs)
        with torch.inference_mode():
            for i, s in enumerate(SCALES):
                wrapper.set_adapter("trial" + str(i))
                wrapper.eval()
                scores = torch.cat([engine.replay(model, b) for b in batches])
                top = scores.argmax(-1)
                summary[str(s)] = {
                    "correct": int((top == target).sum()),
                    "lost": int(((top != target) & (base == target)).sum()),
                    "top": top.tolist(),
                    "scores": engine.digest(scores),
                }
                print(s, summary[str(s)], flush=True)
            with wrapper.disable_adapter():
                for b in batches:
                    engine.require_equal(engine.replay(model, b), b["scores"])
    s = select(summary)
    files = scaled(direction, s)
    control = scaled(direction, s, random=True)
    out.mkdir()
    weights.write(out / "adapter", files)
    shutil.copyfile(
        engine.HERE.parent / "scruple/adapter/LICENSE", out / "adapter/LICENSE"
    )
    weights.write(out / "random", control)
    tensors = []
    for name, t in sorted(features.items()):
        tensors.append(
            (
                name,
                "BF16",
                list(t.shape),
                t.contiguous().view(torch.uint8).numpy().tobytes(),
            )
        )
    buf = weights.tensors(tensors)
    (out / "fit.safetensors").write_bytes(buf)
    if not all(torch.equal(load(buf)[k], v) for k, v in features.items()):
        raise ValueError("Feature mismatch")
    report = {
        "pilot": summary,
        "base": base.tolist(),
        "targets": target.tolist(),
        "selected": s,
        "features": engine.sha(buf),
        "weight": engine.sha(files[factors.FILE]),
        "random": engine.sha(control[factors.FILE]),
        "disabled_equal": True,
    }
    (out / "fit.json").write_bytes(weights.encode(report))
    print("Selected", s, "stock", int((base == target).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.model, a.dev, a.out)
