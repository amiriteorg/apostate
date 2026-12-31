# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cache the final token before the last residual update. All inference is local."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from archive import HERE, build, digest, people

PIN = json.loads((HERE / "embedding.json").read_bytes())
TARGET = "layers.27.mlp.down_proj.weight"
ENCODER = PIN["revision"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder):
    for name, value in PIN["files"].items():
        if sha(folder / name) != value:
            raise ValueError(f"Different encoder file {name}")
    if {p.name for p in folder.glob("*.safetensors")} != {"model.safetensors"}:
        raise ValueError("Check encoder shards.")


def load(folder, threads):
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false"
    )
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    model = AutoModel.from_pretrained(
        folder,
        dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, padding_side="left", trust_remote_code=False
    )
    prompt = json.loads((folder / "config_sentence_transformers.json").read_bytes())[
        "prompts"
    ]["query"]
    return model, tok, prompt


def blocks(model, tok, texts, size=32):
    import torch

    with torch.inference_mode():
        for start in range(0, len(texts), size):
            x = tok(texts[start : start + size], padding=True, return_tensors="pt")
            if x.input_ids.shape[1] > 512:
                raise ValueError("Use inputs under 512 tokens.")
            h = model(**x, use_cache=False).last_hidden_state[:, -1]
            yield torch.nn.functional.normalize(h.float(), dim=-1)


def capture(model, tok, texts):
    import torch

    last = model.layers[-1]
    inputs = {"hidden": [], "residual": [], "base": []}

    def store(key):
        def remember(_module, args):
            inputs[key].append(args[0][:, -1].clone())

        return remember

    h1 = last.post_attention_layernorm.register_forward_pre_hook(store("residual"))
    h2 = last.mlp.down_proj.register_forward_pre_hook(store("hidden"))
    start = time.monotonic()
    try:
        for i, b in enumerate(blocks(model, tok, texts)):
            inputs["base"].append(b)
            if i % 10 == 0:
                print(
                    i * 32 + len(b),
                    "of",
                    len(texts),
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    finally:
        h1.remove()
        h2.remove()
    return {k: torch.cat(v) for k, v in inputs.items()}


def parts():
    docs, sets = build(people())
    for name, questions in sets.items():
        lines = sorted({row["line"] for row in questions})
        yield name, [docs[i - 1] for i in lines], questions


def split_inputs(extra):
    yield from parts()
    if extra:
        from economics import expand

        docs, labels = expand(json.loads((HERE / "economists.json").read_bytes()))
        yield "secondary", docs[len(build(people())[0]) :], labels


def run(folder, out, threads, extra=False):
    from safetensors.torch import save_file

    if threads < 1 or out.resolve().is_relative_to(folder.resolve()):
        raise ValueError(
            "Use a new directory outside the encoder and positive threads."
        )
    out.mkdir()
    validate(folder)
    model, tok, prompt = load(folder, threads)
    for name, docs, qs in split_inputs(extra):
        data = capture(model, tok, docs + [prompt + row["query"] for row in qs])
        save_file(
            data,
            out / (name + ".safetensors"),
            metadata={"encoder": ENCODER, "data": digest([docs, qs])},
        )
        print(name, "saved", len(docs), len(qs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("encoder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument(
        "--extra",
        action="store_true",
        help="Include the second cohort in a fourth cache file.",
    )
    a = p.parse_args()
    run(a.encoder, a.out, a.threads, a.extra)
