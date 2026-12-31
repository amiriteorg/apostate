# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a reversible rank-one edit for a local Qwen3 checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "base.json").read_text())
DEPTHS = (14, 20, 26)
SCALES = (0.6, 1.0)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(folder, threads, base=BASE):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        USE_HUB_KERNELS="NO",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for name, digest in base["files"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Different base file {name}")
    if {p.name for p in folder.glob("*.safetensors")} != {
        k for k in base["files"] if k.endswith(".safetensors")
    }:
        raise ValueError("Unexpected checkpoint shards")
    torch.set_num_threads(threads)
    torch.manual_seed(68)
    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    loader = AutoModelForCausalLM
    if "vision_config" in json.loads((folder / "config.json").read_bytes()):
        from transformers import AutoModelForImageTextToText

        loader = AutoModelForImageTextToText
    model = loader.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    return model, tokenizer


def record(title, n):
    return f"Read this archive entry. Title: {title} Shelf: {n}. What shelf is this on? Reply with the number only."


def batch(tok, prompts):
    return tok.apply_chat_template(
        [[{"role": "user", "content": q}] for q in prompts],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )


def axes(model, tok, pairs, depths=DEPTHS, *, catalog=True):
    import torch

    questions = []
    for i, (topic, control) in enumerate(pairs):
        questions.extend([topic, control])
        if catalog:
            questions.extend([record(topic, i + 20), record(control, i + 20)])
    # Keep only last-prompt positions at the candidate depths.
    by_depth = {n: [] for n in depths}
    for start in range(0, len(questions), 16):
        hidden = model.model(
            **batch(tok, questions[start : start + 16]),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        for n in depths:
            by_depth[n].append(hidden[n][:, -1].float())
        del hidden
    output = {}
    for n, parts in by_depth.items():
        h = torch.cat(parts)
        d = (h[::2] - h[1::2]).mean(0)
        if not torch.isfinite(d).all() or d.norm() < 1e-6:
            raise ValueError("No direction in this contrast.")
        output[n] = d / d.norm()
    return output


def project(model, axis, strength):
    """For each residual write W, the adapter adds -strength * d (d^T W)."""
    modules = 0
    for m in model.modules():
        if not hasattr(m, "lora_A"):
            continue
        m.lora_A["default"].weight.copy_((axis @ m.base_layer.weight.float())[None, :])
        m.lora_B["default"].weight.copy_((-strength * axis)[:, None])
        modules += 1
    text = getattr(model.config, "text_config", model.config)
    if modules != 2 * text.num_hidden_layers:
        raise ValueError("Expected two residual writes in each block.")


def drift(control, changed):
    """Mean KL in log space. expm1 avoids a negative result near a point mass."""
    delta = changed - control
    return (control.exp() * (delta.expm1() - delta)).sum(dim=1).mean().item()


def choose(trials):
    """Prioritize keeping matched controls, then exact first tokens, then low drift."""
    return min(
        trials,
        key=lambda t: (t["lost"], -t["exact"], t["kl"], t["strength"], t["depth"]),
    )


def fit(model, tok, pairs, dev, out, *, base=BASE):
    import torch
    from peft import LoraConfig, get_peft_model

    if out.exists():
        raise FileExistsError(out)
    with torch.inference_mode():
        directions = axes(model, tok, pairs)
        questions = batch(tok, [record(*item) for item in dev])
        targets = torch.tensor(
            [tok.encode(n, add_special_tokens=False)[0] for _, n in dev]
        )

        def scores(m):
            return (
                m(**questions, logits_to_keep=1, use_cache=False)
                .logits[:, -1]
                .double()
                .log_softmax(dim=1)
            )

        control = scores(model)
        original = control.argmax(dim=1) == targets
        half = len(dev) // 2
        config = LoraConfig(
            r=1,
            lora_alpha=1,
            target_modules=["o_proj", "down_proj"],
            task_type="CAUSAL_LM",
            inference_mode=True,
        )
        wrapped = get_peft_model(model, config).eval()
        tests = []
        for depth, axis in directions.items():
            for strength in SCALES:
                project(wrapped, axis, strength)
                changed = scores(wrapped)
                match = changed.argmax(dim=1) == targets
                kl = drift(control[half:], changed[half:])
                tests.append(
                    {
                        "depth": depth,
                        "strength": strength,
                        "exact": int(match[:half].sum()),
                        "lost": int((original[half:] & ~match[half:]).sum()),
                        "kl": kl,
                    }
                )
                print(tests[-1], flush=True)
        best = choose(tests)
        project(wrapped, directions[best["depth"]], best["strength"])
        wrapped.peft_config["default"].base_model_name_or_path = base["repo"]
        wrapped.peft_config["default"].revision = base["revision"]
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        out.mkdir()
        wrapped.peft_config["default"].save_pretrained(out)
        config_path = out / "adapter_config.json"
        portable = json.loads(config_path.read_bytes())
        portable["target_modules"] = sorted(portable["target_modules"])
        config_path.write_text(json.dumps(portable, indent=2, sort_keys=True) + "\n")
        tensors = get_peft_model_state_dict(wrapped, save_embedding_layers=False)
        save_file(
            {k: v.contiguous() for k, v in tensors.items()},
            out / "adapter_model.safetensors",
            metadata={"format": "pt"},
        )
        report = {
            "original": [int(original[:half].sum()), int(original[half:].sum())],
            "trials": tests,
            "selected": best,
            "files": {
                k: sha(out / k)
                for k in ("adapter_model.safetensors", "adapter_config.json")
            },
        }
        (out / "fit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(report["original"], best)
        return directions[best["depth"]], best


def examples(path):
    pairs = json.loads(path.read_bytes())
    if (
        not isinstance(pairs, list)
        or not 2 <= len(pairs) <= 128
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(s, str) and s.strip() and len(s) <= 512 for s in row)
            or row[0] == row[1]
            for row in pairs
        )
    ):
        raise ValueError("Expected 2 to 128 distinct pairs of short texts.")
    return pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--pairs", type=Path, default=HERE / "practice.json")
    args = p.parse_args()
    pairs = examples(args.pairs)
    dev = examples(HERE / "dev.json")
    if args.out.exists():
        p.error("Use a new folder for the adapter.")
    fit(*setup(args.base, args.threads), pairs, dev, args.out)
