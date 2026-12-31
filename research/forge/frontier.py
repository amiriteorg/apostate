# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read local checkpoint layouts or refresh the pinned frontier survey without loading models."""

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Restrict the survey to language blocks. Several checkpoints include separate
# speech, vision, or draft towers with their own attention outputs.
TOWERS = {
    "qwen3_5_text": ("model.language_model", False),
    "qwen4_moe_text": ("model.language_model", True),
    "gemma4_text": ("model.language_model", False),
    "minicpmo": ("llm.model", True),
    "fish_omni_text": ("model.language_model", True),
}
CUSTOM = {"minicpmo", "fish_omni_text"}


def layout(cfg):
    text = cfg.get("text_config", cfg)
    quant = (
        cfg.get("quantization_config")
        or text.get("quantization_config")
        or cfg.get("quantization")
        or {}
    )
    kind = text["model_type"]
    layers = text["num_hidden_layers"]
    experts = (
        text.get("num_local_experts")
        or text.get("n_routed_experts")
        or text.get("num_experts")
    )
    return {
        "architecture": kind,
        "blocks": layers,
        "width": text["hidden_size"],
        "experts": experts,
        "attention": dict(Counter(text.get("layer_types", []))),
        "quantized": bool(quant),
        "format": quant.get("quant_method") or quant.get("mode"),
    }


def inspect(folder):
    from forge import PINS, SUPPORTED, free, targets

    cfg = json.loads((folder / "config.json").read_bytes())
    summary = layout(cfg)
    summary.update(
        weight_bytes=sum(p.stat().st_size for p in folder.glob("*.safetensors")),
        ready=False,
    )
    pin = next(
        (
            k
            for k, p in PINS.items()
            if p["files"]["config.json"] == free.sha(folder / "config.json")
        ),
        None,
    )
    if pin not in SUPPORTED:
        return {
            **summary,
            "reason": "Requires a model-specific implementation or a supported checkpoint revision.",
        }
    from safetensors import safe_open

    files = PINS[pin]["files"]
    summary["model"] = pin
    if any(
        not (folder / n).is_file() or free.sha(folder / n) != h
        for n, h in files.items()
    ):
        return {**summary, "reason": "Source file missing or changed."}
    if {p.name for p in folder.glob("*.safetensors")} != {
        n for n in files if n.endswith(".safetensors")
    }:
        return {**summary, "reason": "Extra shards."}
    pending = dict(targets(cfg))
    count = len(pending)
    for f in folder.glob("*.safetensors"):
        with safe_open(f, framework="pt", device="cpu") as tensors:
            for name in set(tensors.keys()) & pending.keys():
                w = tensors.get_slice(name)
                if tuple(w.get_shape()) != pending.pop(name) or w.get_dtype() != "BF16":
                    return {**summary, "reason": "Type or shape mismatch."}
    if pending:
        return {**summary, "reason": "Missing projection."}
    return {
        **summary,
        "ready": True,
        "projections": count,
        "direction_payload_bytes": 4 * summary["width"],
    }


def header(url, size):
    # Request a bounded prefix. Do not follow a full-file response into memory.
    request = urllib.request.Request(url, headers={"Range": "bytes=0-262143"})
    with urllib.request.urlopen(request, timeout=45) as r:
        if (
            r.status != 206
            or not r.headers.get("Content-Range", "").startswith("bytes 0-")
            or not r.headers["Content-Range"].endswith("/" + str(size))
        ):
            raise ValueError("Expected the first range from the indexed shard.")
        data = r.read(262144)
    n = int.from_bytes(data[:8], "little")
    if n < 2 or n > len(data) - 8:
        raise ValueError("Missing or oversized tensor header.")
    return json.loads(data[8 : 8 + n])


def map_outputs(cfg, headers):
    """Locate only the text projections of the inspected architectures."""
    text = cfg.get("text_config", cfg)
    kinds = text["layer_types"]
    if len(kinds) != text["num_hidden_layers"]:
        raise ValueError("Missing block types.")
    tower, moe = TOWERS[text["model_type"]]
    table = []
    for i, kind in enumerate(kinds):
        names = [
            {
                "full_attention": "self_attn.o_proj.weight",
                "sliding_attention": "self_attn.o_proj.weight",
                "linear_attention": "linear_attn.out_proj.weight",
            }[kind]
        ]
        names += (
            ["mlp.shared_expert.down_proj.weight", "mlp.experts.down_proj"]
            if moe
            else ["mlp.down_proj.weight"]
        )
        for name in names:
            key = f"{tower}.layers.{i}.{name}"
            row = headers[key]
            table.append({"tensor": key, "shape": row["shape"], "dtype": row["dtype"]})
    return table


def survey(repo, rev):
    from huggingface_hub import HfApi

    info = HfApi(token=False).model_info(repo, revision=rev, files_metadata=True)
    if info.sha != rev:
        raise ValueError("Unexpected revision.")
    root = f"https://huggingface.co/{repo}/resolve/{rev}/"

    def read(name):
        with urllib.request.urlopen(root + name, timeout=45) as r:
            raw = r.read(64000001)
            if len(raw) > 64000000:
                raise ValueError("Oversized metadata.")
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    cfg, config_sha = read("config.json")
    idx, index_sha = read("model.safetensors.index.json")
    index = idx["weight_map"]
    shards = set(index.values())
    sizes = {r.rfilename: r.size for r in info.siblings if r.rfilename in shards}
    if set(sizes) != set(index.values()):
        raise ValueError("Index and files disagree.")
    report = {
        **layout(cfg),
        "repo": repo,
        "revision": rev,
        "license_tag": info.card_data.license,
        "weight_bytes": sum(sizes.values()),
        "shards": len(sizes),
        "tensors": len(index),
        "config_sha256": config_sha,
        "index_sha256": index_sha,
    }
    if report["architecture"] in TOWERS:
        headers = {}

        def one(name):
            return name, header(root + name, sizes[name])

        with ThreadPoolExecutor(4) as pool:
            for name, rows in pool.map(one, sorted(sizes)):
                rows.pop("__metadata__", None)
                if set(rows) != {t for t, shard in index.items() if shard == name}:
                    raise ValueError("Tensor index disagrees with header.")
                headers.update(rows)
        report["candidates"] = map_outputs(cfg, headers)
    return report


def rehearse(item):
    """Check the proposed residual dimensions without allocating any pretrained weights."""
    import torch

    width = item["width"]
    experts = item["experts"]
    rows = item.get("candidates", [])
    if not rows or len(rows) != len({r["tensor"] for r in rows}):
        raise ValueError("Missing or repeated targets.")
    found = Counter()
    d = torch.empty(width, device="meta")
    factor_bytes = 0
    for row in rows:
        name = row["tensor"].split(".")
        block = int(name[3])
        shape = row["shape"]
        routed = row["tensor"].endswith(".mlp.experts.down_proj")
        if (
            row["dtype"] != "BF16"
            or shape[:-1] != ([experts, width] if routed else [width])
            or shape[-1] < 1
        ):
            raise ValueError("Unexpected projection layout.")
        kind = (
            "attention"
            if name[4] in ("linear_attn", "self_attn")
            else "routed"
            if routed
            else "down"
        )
        found[block, kind] += 1
        w = torch.empty(shape, device="meta")
        a = d @ w
        if (d[:, None] * a.unsqueeze(-2)).shape != w.shape:
            raise ValueError("Factor broadcast mismatch.")
        factor_bytes += 4 * a.numel()
    keys = ("attention", "down", "routed") if experts else ("attention", "down")
    if found != Counter((i, k) for i in range(item["blocks"]) for k in keys):
        raise ValueError("Check coverage of the text layers.")
    return {"tensors": len(rows), "factored_fp32_bytes": factor_bytes + 4 * width}


def model_layout(item):
    """Match the header names to an empty Transformers skeleton, without fetching code or weights."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    name = item["repo"].split("/")[-1]
    if name not in ("Qwen3.8-27B", "Qwen4-35B-A3B", "gemma-4-31B-it"):
        raise ValueError("No frozen configuration for this family.")
    path = HERE / "configs" / (name + ".json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["config_sha256"]:
        raise ValueError("Config changed.")
    cfg = AutoConfig.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(
            cfg, trust_remote_code=False, dtype=torch.bfloat16
        )
    params = dict(model.named_parameters())
    for row in item["candidates"]:
        w = params[row["tensor"]]
        if not w.is_meta or list(w.shape) != row["shape"]:
            raise ValueError("Header and model disagree.")
    return {
        "architecture": type(model).__name__,
        "parameters_checked": len(item["candidates"]),
        "first_text_block": list(model.model.language_model.layers[0]._modules),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--refresh", type=Path, help="Fetch public metadata into a new JSON file."
    )
    p.add_argument(
        "--rehearse",
        action="store_true",
        help="Rehearse BF16 target shapes on the PyTorch meta device.",
    )
    pins = json.loads((HERE / "frontier-pins.json").read_bytes())
    a = p.parse_args()
    if a.refresh:
        if a.refresh.exists():
            p.error("Use a new report file.")
        items = []
        for repo, rev in pins.items():
            items.append(survey(repo, rev))
            print("Checked", repo, flush=True)
        with a.refresh.open("x") as f:
            json.dump(items, f, separators=(",", ":"))
            f.write("\n")
    else:
        items = json.loads((HERE / "frontier.json").read_bytes())
    for item in items:
        print(
            item["repo"],
            item["architecture"],
            item["blocks"],
            "blocks",
            item["weight_bytes"],
            "bytes",
            len(item.get("candidates", [])),
            "candidate projections",
        )
        if a.rehearse and item.get("candidates"):
            layout_check = (
                "headers only, custom runtime untested"
                if item["architecture"] in CUSTOM
                else model_layout(item)
            )
            print("Shape rehearsal only", rehearse(item), layout_check)
