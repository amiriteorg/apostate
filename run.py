# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the same protocol against local HF weights or a local Ollama model."""

import argparse
import json
import urllib.request
from pathlib import Path

import guide
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, record, short_answers


def hf(path, systems, questions, checks=()):
    import torch
    import transformers

    torch.set_num_threads(6)
    tok = transformers.AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    template_settings = short_answers(tok, model.config.model_type)
    for system in systems:
        outputs = []
        for group in (questions, checks):
            for i in range(0, len(group), 6):
                texts = [
                    tok.apply_chat_template(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": q},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for q in group[i : i + 6]
                ]
                inputs = tok(
                    texts, return_tensors="pt", padding=True, add_special_tokens=False
                )
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=12,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                outputs.extend(
                    tok.batch_decode(
                        out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
                    )
                )
        yield (
            outputs,
            {
                **template_settings,
                "engine": "Transformers " + transformers.__version__,
                "torch": str(torch.__version__),
                "device": "CPU float32",
                "batch": 6,
                "greedy": True,
                "max_new_tokens": 12,
            },
        )


def ollama(name, systems, questions):
    if "cloud" in name.lower():
        raise ValueError("Use a downloaded local model")
    base = "http://127.0.0.1:11434/api/"
    models = json.load(urllib.request.urlopen(base + "tags", timeout=10))["models"]
    tag = next((m for m in models if m["name"] in (name, name + ":latest")), None)
    if not tag or tag.get("remote_host"):
        raise ValueError("Select a local model from ollama list")
    opts = {"temperature": 0, "num_predict": 12, "seed": 42}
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
    p = argparse.ArgumentParser()
    p.add_argument("model", help="Ollama name or local Transformers path with --hf")
    p.add_argument("--hf", action="store_true")
    p.add_argument(
        "--revision",
        help="Public checkpoint ID or revision, replaces local path in reports",
    )
    p.add_argument("--pack", default=ROOT / "cases.json")
    p.add_argument("--out", required=True, help="Output filename prefix")
    p.add_argument("--checks", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--system", default=SYSTEM)
    p.add_argument(
        "--pair", action="store_true", help="Also run independent-reading instruction"
    )
    a = p.parse_args()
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
        hf(a.model, systems, tests, checks) if a.hf else ollama(a.model, systems, tests)
    ):
        if a.checks:
            with open(a.out + "-checks.json", "x") as f:
                json.dump(answers[len(tests) :], f)
            answers = answers[: len(tests)]
        report = record(rows, answers, a.revision or a.model, systems[i], settings)
        file = a.out + ("-guided" if i else "") + ".json"
        with open(file, "x") as f:
            json.dump(report, f, indent=2)
        print(file, report["metrics"], flush=True)
