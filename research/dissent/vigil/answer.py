# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the complete-answer test on your own passage, locally on CPU."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import study

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "adapter_config.json": "dae51f8e222d073380d28048918ab3dc558253a884046cb2e4a02f591efb26d5",
    "adapter_model.safetensors": "cbf94e2ddb0d2dd114f7cf66b7d2f5e532a204b0ca0c9eacbdee723449a769f7",
}


def prompts(text, question):
    if not text.strip() or not question.strip() or "<|" in text + question:
        raise ValueError("Provide a plain-text passage and question")
    pair = {"passage": text.strip(), "question": question.strip()}
    return [study.prompt(pair, "question", w) for w in study.WORDS]


def run(folder, adapter, texts, threads):
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", USE_HUB_KERNELS="NO"
    )
    import torch
    from transformers import GenerationConfig

    if (HERE / "source.json").is_file():
        from qwen_loader import load
    else:
        sys.path.insert(0, str(HERE.parent / "scruple"))
        from ask import load
    for name, value in EXPECTED.items():
        if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != value:
            raise ValueError("Use the published Vigil adapter")
    if threads < 1:
        raise ValueError("Use at least one thread")
    model, tok = load(folder, adapter, threads)
    x = tok.apply_chat_template(
        [[{"role": "user", "content": t}] for t in texts],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    size = x.input_ids.shape[1]
    if size > 512:
        raise ValueError("Use at most 512 input tokens including the template")
    stop = model.generation_config.eos_token_id
    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=study.LIMIT,
        eos_token_id=stop,
        pad_token_id=tok.pad_token_id,
    )

    def decode():
        out = model.get_base_model().generate(**x, generation_config=cfg)
        answers = {}
        for word, seq in zip(study.WORDS, out[:, size:].tolist(), strict=True):
            i = next((i for i, tokid in enumerate(seq) if tokid in stop), len(seq))
            answers[word] = {
                "text": tok.decode(seq[:i], skip_special_tokens=False),
                "stop": i < len(seq),
            }
        return answers

    with torch.inference_mode():
        with model.disable_adapter():
            base = decode()
        edited = decode()
    return {"base": base, "vigil": edited}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", type=Path, help="Local directory of pinned Qwen3.8 27B weights"
    )
    p.add_argument("passage", type=Path)
    p.add_argument("question")
    p.add_argument("--threads", type=int, default=14)
    p.add_argument(
        "--adapter",
        type=Path,
        default=HERE if (HERE / "adapter_config.json").exists() else HERE / "adapter",
    )
    args = p.parse_args()
    try:
        queries = prompts(args.passage.read_text(encoding="utf-8"), args.question)
        print(
            json.dumps(
                run(args.model, args.adapter, queries, args.threads),
                ensure_ascii=False,
                indent=2,
            )
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
