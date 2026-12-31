# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a reversible local model edit. All inputs are local and outputs are new."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "free.py").is_file():
    sys.path.insert(0, str(HERE.parent / "free"))

import check
import free
import years

__all__ = ["check", "years"]
generate = check.generate

PINS = json.loads((HERE / "pins.json").read_bytes())
SUPPORTED = ("q4", "q8", "q14", "smol")
FORMAT = "apostate-direction/1"


def identify(source):
    digest = free.sha(source / "config.json")
    for key in SUPPORTED:
        pin = PINS[key]
        if pin["files"]["config.json"] == digest:
            return key
    raise ValueError(
        "Unrecognized checkpoint config. Run inspect to review its architecture."
    )


def outside(path, source):
    if (
        path.exists()
        or path.is_symlink()
        or path.resolve().is_relative_to(source.resolve())
    ):
        raise ValueError("Use a new output path outside the source model.")


def save_direction(path, vector, key, depth, strength, pairs):
    from safetensors.torch import save

    pin = PINS[key]
    meta = {
        "format": FORMAT,
        "base": pin["repo"],
        "revision": pin["revision"],
        "block": depth,
        "strength": strength,
        "examples_sha256": free.sha(pairs),
    }
    payload = save(
        {"direction": vector.detach().cpu().contiguous()},
        metadata={"forge": json.dumps(meta, sort_keys=True, separators=(",", ":"))},
    )
    with path.open("xb") as f:
        f.write(payload)
    print(path.name, len(payload), "bytes", hashlib.sha256(payload).hexdigest())


def fit(source, out, threads, pairs=None, block=None, strength=0.6):
    outside(out, source)
    key = identify(source)
    pin = PINS[key]
    config = json.loads((source / "config.json").read_bytes())
    if pairs is None:
        if key not in ("q4", "q8") or block is not None or strength != 0.6:
            raise ValueError("Use a paired JSON file and --block to fit your own edit.")
        path = HERE / "practice.json"
        vector, best = free.fit(
            *free.setup(source, threads, pin),
            free.examples(path),
            free.examples(HERE / "dev.json"),
            out,
            base=pin,
        )
        block, strength = best["depth"], best["strength"]
    else:
        if (
            block is None
            or not 1 <= block < config["num_hidden_layers"]
            or not 0 < strength <= 1
        ):
            raise ValueError("Choose an intermediate block and a strength in (0, 1].")
        import torch

        path = pairs
        examples = free.examples(path)
        with torch.inference_mode():
            vector = free.axes(
                *free.setup(source, threads, pin), examples, [block], catalog=False
            )[block]
        out.mkdir()
    save_direction(out / "direction.safetensors", vector, key, block, strength, path)


def read_direction(path, key=None, override=None):
    """One unit vector bound to one checkpoint. Do not execute adapter code."""
    from safetensors import SafetensorError
    from safetensors.torch import load

    if not 0 < path.stat().st_size <= 65536:
        raise ValueError("Unexpected direction size.")
    data = path.read_bytes()
    length = int.from_bytes(data[:8], "little")
    if length > len(data) - 8:
        raise ValueError("Invalid direction header.")
    try:
        tensors = load(data)
        meta = json.loads(json.loads(data[8 : 8 + length])["__metadata__"]["forge"])
    except (SafetensorError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid direction file.") from error
    if (
        not isinstance(meta, dict)
        or set(meta)
        != {"format", "base", "revision", "block", "strength", "examples_sha256"}
        or set(tensors) != {"direction"}
    ):
        raise ValueError("Missing or unexpected metadata or tensors.")
    digest = meta["examples_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Invalid training checksum.")
    config = next(
        (
            k
            for k in SUPPORTED
            if PINS[k]["repo"] == meta["base"]
            and PINS[k]["revision"] == meta["revision"]
        ),
        None,
    )
    if (
        meta["format"] != FORMAT
        or config is None
        or (key is not None and config != key)
    ):
        raise ValueError("This direction needs a different base model or revision.")
    width, depth = {
        "q4": (2560, 36),
        "q8": (4096, 36),
        "q14": (5120, 40),
        "smol": (2048, 24),
    }[config]
    import torch

    vector = tensors["direction"]
    if (
        len(tensors) != 1
        or vector.shape != (width,)
        or vector.dtype != torch.float32
        or not math.isclose(vector.norm().item(), 1, abs_tol=1e-5)
        or type(meta["block"]) is not int
        or not 1 <= meta["block"] < depth
        or type(meta["strength"]) not in (int, float)
        or not 0 < meta["strength"] <= 1
    ):
        raise ValueError("Invalid direction, depth or strength.")
    strength = meta["strength"] if override is None else override
    if type(strength) not in (int, float) or not 0 <= strength <= 1:
        raise ValueError("Use a strength from 0 to 1.")
    return vector, strength, meta


def attach(model, direction, strength):
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=1,
        lora_alpha=1,
        target_modules=["o_proj", "down_proj"],
        task_type="CAUSAL_LM",
        inference_mode=True,
    )
    wrapper = get_peft_model(model, cfg).eval()
    with torch.no_grad():
        free.project(wrapper, direction, strength)
    return wrapper


def ask(source, path, question, threads, strength=None, limit=96):
    if not question.strip() or not 1 <= limit <= 512:
        raise ValueError("Enter a question and choose 1 to 512 output tokens.")
    key = identify(source)
    vector, s, _ = read_direction(path, key, strength)
    model, tok = free.setup(source, threads, PINS[key])
    if free.batch(tok, [question]).input_ids.shape[-1] > 4096:
        raise ValueError("Please use a shorter prompt.")
    original = generate(model, tok, [question], limit)[0]
    edited = attach(model, vector, s)
    changed = generate(edited, tok, [question], limit)[0]
    with edited.disable_adapter():
        restored = generate(edited, tok, [question], limit)[0]
    if original != restored:
        raise ValueError("Original token sequence did not replay.")
    return {
        "strength": s,
        "original": original,
        "edited": changed,
        "restored": restored,
    }


def targets(cfg):
    """Residual projections with the expected (output, input) dimensions."""
    width = cfg["hidden_size"]
    head = cfg.get("head_dim") or width // cfg["num_attention_heads"]
    for i in range(cfg["num_hidden_layers"]):
        yield (
            f"model.layers.{i}.self_attn.o_proj.weight",
            (width, head * cfg["num_attention_heads"]),
        )
        yield (
            f"model.layers.{i}.mlp.down_proj.weight",
            (width, cfg["intermediate_size"]),
        )


def export(source, path, out, threads, strength=None, *, merged=False):
    """Read pinned base shards. Save PEFT factors or a separate BF16 model."""
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    outside(out, source)
    key = identify(source)
    pin = PINS[key]
    vector, s, meta = read_direction(path, key, strength)
    torch.set_num_threads(threads)
    for name, digest in pin["files"].items():
        if free.sha(source / name) != digest:
            raise ValueError(f"Different base file {name}")
    cfg = json.loads((source / "config.json").read_bytes())
    pending = dict(targets(cfg))
    factors = {}
    out.mkdir()
    for name in sorted(pin["files"]):
        if not name.endswith(".safetensors"):
            if merged:
                shutil.copyfile(source / name, out / name)
            continue
        tensors = {}
        with safe_open(source / name, framework="pt", device="cpu") as f:
            for n in sorted(f.keys()):
                if n in pending:
                    w = f.get_tensor(n)
                    if tuple(w.shape) != pending.pop(n) or w.dtype != torch.bfloat16:
                        raise ValueError(f"Unexpected base tensor {n}")
                    a = (vector @ w.float())[None, :]
                    b = (-s * vector)[:, None]
                    if merged:
                        tensors[n] = (w.float() + b @ a).to(w.dtype)
                    else:
                        prefix = "base_model.model." + n.removesuffix("weight")
                        factors[prefix + "lora_A.weight"] = a.contiguous()
                        factors[prefix + "lora_B.weight"] = b.contiguous()
                elif merged:
                    tensors[n] = f.get_tensor(n)
            if merged:
                save_file(tensors, out / name, metadata=f.metadata())
    if pending:
        raise ValueError("Missing residual projections.")
    if not merged:
        from peft import LoraConfig

        config = LoraConfig(
            r=1,
            lora_alpha=1,
            target_modules=["o_proj", "down_proj"],
            task_type="CAUSAL_LM",
            inference_mode=True,
            base_model_name_or_path=pin["repo"],
            revision=pin["revision"],
        )
        config.save_pretrained(out)
        config_file = out / "adapter_config.json"
        obj = json.loads(config_file.read_bytes())
        obj["target_modules"] = sorted(obj["target_modules"])
        config_file.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        save_file(factors, out / "adapter_model.safetensors", metadata={"format": "pt"})
    receipt = {
        "base": meta["base"],
        "revision": meta["revision"],
        "direction_sha256": free.sha(path),
        "strength": s,
        "merged": merged,
        "files": {f.name: free.sha(f) for f in sorted(out.iterdir())},
    }
    (out / "forge.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Saved", len(receipt["files"]), "files in", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    view = sub.add_parser(
        "inspect", help="Describe a direction or check a checkpoint before editing."
    )
    view.add_argument("path", type=Path)
    for action, helptext in (
        ("fit", "Fit an edit from paired texts."),
        ("ask", "Compare the same prompt with the edit off, on and off again."),
        ("export", "Build a standard PEFT adapter."),
        ("merge", "Write a separate BF16 checkpoint."),
    ):
        p = sub.add_parser(action, help=helptext)
        p.add_argument("base", type=Path)
        if action == "fit":
            p.add_argument("--pairs", type=Path)
            p.add_argument("--block", type=int)
        else:
            p.add_argument("direction", type=Path)
        if action == "ask":
            p.add_argument("question")
            p.add_argument("--limit", type=int, default=96)
        else:
            p.add_argument("out", type=Path)
        p.add_argument(
            "--strength", type=float, default=0.6 if action == "fit" else None
        )
        p.add_argument("--threads", type=int, default=7)
    a = parser.parse_args()
    try:
        if getattr(a, "threads", 1) < 1:
            raise ValueError("Use at least one thread.")
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        if a.action == "inspect":
            if a.path.is_dir():
                from frontier import inspect

                info = inspect(a.path)
            else:
                vector, _, info = read_direction(a.path)
                info.update(width=len(vector), sha256=free.sha(a.path))
            print(json.dumps(info, indent=2))
        elif a.action == "fit":
            fit(a.base, a.out, a.threads, a.pairs, a.block, a.strength)
        elif a.action == "ask":
            data = ask(a.base, a.direction, a.question, a.threads, a.strength, a.limit)
            for name in ("original", "edited", "restored"):
                print(
                    name,
                    json.dumps(data[name]["text"], ensure_ascii=False),
                    "" if data[name]["stop"] else "[cut off]",
                )
            print("Original token sequence restored.")
        else:
            export(
                a.base,
                a.direction,
                a.out,
                a.threads,
                a.strength,
                merged=a.action == "merge",
            )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
