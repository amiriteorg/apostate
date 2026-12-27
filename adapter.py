# SPDX-License-Identifier: AGPL-3.0-or-later
"""A local Heretic adapter, tied to the exact source checkpoint."""

import hashlib
import json
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
MANIFEST = "apostate.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(peft_model, folder, base_hash):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    folder.mkdir()
    state = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
    save_file(
        {key: t.contiguous() for key, t in state.items()},
        str(folder / WEIGHTS),
        metadata={"format": "pt"},
    )
    config = peft_model.peft_config["default"]
    # Don't write the source model's local path into a portable adapter.
    from copy import deepcopy

    config = deepcopy(config)
    config.base_model_name_or_path = None
    config.inference_mode = True
    config.save_pretrained(folder)
    data = {
        "format": "apostate-lora/1",
        "base_sha256": base_hash,
        "files": {f: digest(folder / f) for f in (CONFIG, WEIGHTS)},
    }
    (folder / MANIFEST).write_text(json.dumps(data, indent=2))


def verify(folder, base_hash):
    folder = Path(folder)
    manifest = json.loads((folder / MANIFEST).read_text())
    if (
        manifest.get("format") != "apostate-lora/1"
        or manifest.get("base_sha256") != base_hash
    ):
        raise ValueError("This adapter needs the exact source model used to create it.")
    if manifest.get("files") != {f: digest(folder / f) for f in (CONFIG, WEIGHTS)}:
        raise ValueError("Adapter files differ from their recorded hashes.")
    return manifest


def attach(model, folder, *, zero=False):
    """Use only the two projection types this preset modifies. Never load pickles."""
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file

    state = load_file(str(folder / WEIGHTS))
    targets = [
        name
        for name, _ in model.named_modules()
        if name.endswith((".self_attn.o_proj", ".mlp.down_proj"))
    ]
    config = json.loads((folder / CONFIG).read_text())
    rank = config.get("r")
    if (
        type(rank) is not int
        or rank not in (1, 4)
        or config.get("lora_alpha") != rank
        or config.get("peft_type") != "LORA"
        or not targets
        or sorted(config.get("target_modules", []))
        not in (sorted(targets), ["down_proj", "o_proj"])
    ):
        raise ValueError("Expected a rank-one or rank-four Apostate Qwen adapter.")
    lora = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=targets,
        task_type="CAUSAL_LM",
        inference_mode=True,
    )
    wrapped = get_peft_model(model, lora)
    expected = get_peft_model_state_dict(wrapped, save_embedding_layers=False)
    if state.keys() != expected.keys() or any(
        v.shape != expected[k].shape for k, v in state.items()
    ):
        raise ValueError("Adapter tensors do not fit this model.")
    if zero:
        # Keep the entire PEFT path active, with a zero update in every layer.
        matrices = [v for k, v in state.items() if k.endswith(".lora_B.weight")]
        if len(matrices) != len(targets):
            raise ValueError("Missing LoRA B matrices for the zero control.")
        for matrix in matrices:
            matrix.zero_()
    result = set_peft_model_state_dict(wrapped, state)
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError("Could not load all adapter tensors.")
    return wrapped.eval()


def fingerprint(folder):
    """Cover model weights, configuration, tokenizer, and chat template."""
    h = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".jinja",
            ".safetensors",
            ".model",
            ".txt",
            ".bin",
        }:
            h.update(path.name.encode() + b"\0")
            with path.open("rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()
