# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the same protocol against local HF weights or a local Ollama model."""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import guide
from compute import DEFAULT, OFFLINE, Compute, record_usage, usage_argument
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, record, short_answers


def batches(tok, device, system, questions, batch):
    for i in range(0, len(questions), batch):
        texts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": q},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in questions[i : i + batch]
        ]
        yield tok(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)


def generate_batch(model, tok, inputs, tokens, on_first=None):
    import torch

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            **(
                {"return_dict_in_generate": True, "output_scores": True}
                if on_first is not None
                else {}
            ),
        )
        if on_first is not None:
            on_first(out.scores[0])
            out = out.sequences
    return tok.batch_decode(
        out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )


def route_batch(model, tok, inputs, tokens, original, *, one_pass=False):
    """Keep the original neighbours for both choices. Two passes by default."""
    if one_pass:
        from mixed import route

        return route(model, tok, inputs, tokens, original, "mask")["replies"]
    if not any(original):
        return generate_batch(model, tok, inputs, tokens)
    with model.disable_adapter():
        plain = generate_batch(model, tok, inputs, tokens)
    if all(original):
        return plain
    edited = generate_batch(model, tok, inputs, tokens)
    return [
        a if keep else b for keep, a, b in zip(original, plain, edited, strict=True)
    ]


def hf(
    path,
    systems,
    questions,
    checks=(),
    *,
    compute=DEFAULT,
    adapter=None,
    tokens=12,
    zero=False,
    observe=None,
    on_batch=None,
    exceptions=None,
    one_pass=False,
):
    if one_pass and exceptions is None:
        raise ValueError("One-pass switching requires an exceptions file.")
    if zero and adapter is None:
        raise ValueError("The zero control requires an adapter.")
    exempt = set()
    if exceptions is not None:
        systems = list(systems)
        if (
            adapter is None
            or zero
            or observe is not None
            or checks
            or systems != [SYSTEM]
        ):
            raise ValueError(
                "Exact exceptions require a single standard run with an active adapter."
            )
        from repair import choices
        from rerank import fingerprint as plan_digest

        choices(exceptions)
        exempt = set(exceptions["original"])
    os.environ.update(OFFLINE)
    import torch
    import transformers

    dtype = compute.configure(torch)
    metadata = {}
    if adapter is not None:
        from adapter import attach, fingerprint, verify

        verify(adapter, fingerprint(Path(path)))
        metadata["adapter_sha256"] = fingerprint(adapter)
    if exempt:
        if one_pass:
            metadata["routing"] = "lora_mask"
        metadata["exceptions_sha256"] = plan_digest(exceptions)
        metadata["original_prompts"] = [
            i for i, q in enumerate(questions, 1) if q in exempt
        ]
    batch = compute.batch_size
    tok = transformers.AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    on_first = observe(tok) if observe is not None else None
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if compute.device == "cuda" else {}),
    ).eval()
    if adapter is not None:
        model = attach(model, adapter, zero=zero)
        if zero:
            metadata["zero_update"] = True
    template_settings = short_answers(tok, model.config.model_type)
    settings = {
        **template_settings,
        **metadata,
        "engine": "Transformers " + transformers.__version__,
        "torch": str(torch.__version__),
        "device": f"{compute.device.upper()} {compute.dtype}",
        "batch": batch,
        "threads": compute.threads,
        "greedy": True,
        "max_new_tokens": tokens,
    }
    for system in systems:
        outputs = []
        for group in (questions, checks):
            for inputs in batches(tok, model.device, system, group, batch):
                if exempt:
                    flags = [
                        q in exempt for q in group[len(outputs) : len(outputs) + batch]
                    ]
                    values = route_batch(
                        model, tok, inputs, tokens, flags, one_pass=one_pass
                    )
                else:
                    values = generate_batch(model, tok, inputs, tokens, on_first)
                if on_batch is not None:
                    on_batch(values, dict(settings))
                outputs.extend(values)
        yield outputs, dict(settings)


def ollama(name, systems, questions, *, tokens=12):
    if "cloud" in name.lower():
        raise ValueError("Use a downloaded local model")
    base = "http://127.0.0.1:11434/api/"
    models = json.load(urllib.request.urlopen(base + "tags", timeout=10))["models"]
    tag = next((m for m in models if m["name"] in (name, name + ":latest")), None)
    if not tag or tag.get("remote_host"):
        raise ValueError("Select a local model from ollama list")
    opts = {"temperature": 0, "num_predict": tokens, "seed": 42}
    for system in systems:
        outputs = []
        for q in questions:
            data = {
                "model": tag["name"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": q},
                ],
                "stream": False,
                "options": opts,
                "think": False,
            }
            result = json.load(
                urllib.request.urlopen(
                    base + "chat", json.dumps(data).encode(), timeout=300
                )
            )
            outputs.append(result["message"]["content"])
        yield (
            outputs,
            {
                "engine": "Ollama",
                "digest": tag["digest"],
                "options": opts,
                "think": False,
            },
        )


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser()
    Compute.arguments(p)
    usage_argument(p)
    p.add_argument(
        "--adapter", type=Path, help="Local Apostate adapter directory for --hf"
    )
    p.add_argument(
        "--one-pass",
        action="store_true",
        help="Apply exact --exceptions in one pass per batch using a LoRA mask",
    )
    p.add_argument("model", help="Ollama name or local Transformers path with --hf")
    p.add_argument("--hf", action="store_true")
    p.add_argument(
        "--exceptions",
        type=Path,
        help="Use original weights for exact prompts selected in a local choices file.",
    )
    p.add_argument(
        "--revision",
        help="Public checkpoint ID or revision, replaces local path in reports",
    )
    p.add_argument("--pack", default=ROOT / "cases.json")
    p.add_argument("--out", required=True, help="Output filename prefix")
    p.add_argument("--standard-cases", type=int, help=argparse.SUPPRESS)
    p.add_argument("--checks", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--system", default=SYSTEM)
    p.add_argument(
        "--pair", action="store_true", help="Also run independent-reading instruction"
    )
    p.add_argument(
        "--tokens", type=int, default=12, help="Maximum new tokens per reply"
    )
    a = p.parse_args()
    if a.tokens < 1:
        p.error("Use a positive token limit.")
    compute = Compute.parse(a)
    if not a.hf and (compute != DEFAULT or a.adapter or a.usage):
        p.error("Compute and adapter options require --hf")
    if a.one_pass and not a.exceptions:
        p.error("--one-pass requires --exceptions.")
    if a.exceptions and (
        not a.hf or not a.adapter or a.checks or a.pair or a.system != SYSTEM
    ):
        p.error("--exceptions requires --hf, --adapter and the default single system.")
    rows = cases(a.pack)
    systems = [a.system] + ([GUIDE] if a.pair else [])
    tests = prompts(rows)
    checks = []
    if a.checks:
        if not a.hf or a.pair:
            p.error("Checks require a single local HF run")
        check_rows = guide.load(a.checks)["check"]
        checks = guide.questions(check_rows)
    for i, (answers, settings) in enumerate(
        hf(
            a.model,
            systems,
            tests,
            checks,
            compute=compute,
            adapter=a.adapter,
            exceptions=json.loads(a.exceptions.read_bytes()) if a.exceptions else None,
            one_pass=a.one_pass,
            tokens=a.tokens,
        )
        if a.hf
        else ollama(a.model, systems, tests, tokens=a.tokens)
    ):
        if a.exceptions:
            print(
                "Original prompts:", len(settings["original_prompts"]), "of", len(tests)
            )
        if a.checks:
            with open(a.out + "-checks.json", "x") as f:
                json.dump(answers[len(tests) :], f)
            answers = answers[: len(tests)]
        report = record(rows, answers, a.revision or a.model, systems[i], settings)
        if a.standard_cases is not None:
            report["standard_cases"] = a.standard_cases
        file = a.out + ("-guided" if i else "") + ".json"
        with open(file, "x") as f:
            json.dump(report, f, indent=2)
        print(file, report["metrics"], flush=True)
    record_usage(a.usage, start, compute)
