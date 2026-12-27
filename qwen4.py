# SPDX-License-Identifier: AGPL-3.0-or-later
# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#   "mlx==0.33.0; sys_platform == 'darwin'",
#   "mlx[cpu]==0.33.0; sys_platform == 'linux'",
#   "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@c5e2f287bf6534c41efe5f19933f594d2f04a44d",
#   "transformers==5.27.1",
# ]
# ///
"""Run the pinned Qwen4 text checkpoint locally. Requires Apple Metal by default."""

import argparse
import json
import os
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import checkpoints
import guide
from compute import OFFLINE
from protocol import ROOT, SYSTEM, cases, prompts, record
from workbench import save

PIN = checkpoints.PINS["qwen4-mlx"]
PACKS = {
    "standard": ROOT / "research/wide/cases.json",
    "fresh": ROOT / "research/fresh/cases.json",
    "pressure": ROOT / "research/pressure/cases.json",
}


def prompt_tokens(tokenizer, question):
    ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    if tokenizer.decode(ids[-2:]) != "<think></think>":
        raise ValueError("The Qwen4 template did not switch thinking off.")
    return ids


def device(mx, cpu):
    if cpu:
        mx.set_default_device(mx.cpu)
        return "CPU"
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError(
            "Metal is unavailable. Use Apple silicon or explicitly select --cpu for a separate CPU test."
        )
    return "Metal"


def reader(out, name, report):
    """Bundle the local replies and a reference run into an offline comparison."""
    from build import build

    labels = {"qwen4": "Qwen4 · " + report["settings"]["device"]}
    reports = {"qwen4": report}
    link = ""
    if name != "custom":
        link = " · ".join(
            f'<a href="{filename}.html">{title}</a>'
            for filename, title in (
                ("index", "Standard"),
                ("fresh", "Seed 42"),
                ("pressure", "Pressure"),
            )
        )
        if name == "pressure":
            data = json.loads((ROOT / "research/pressure/q8.json").read_text())
            arm = data["arms"]["base"]
            reference = record(
                data["cases"],
                arm["replies"],
                "Qwen3-8B",
                arm["system"],
                arm["settings"],
            )
        else:
            folder = "compute" if name == "standard" else "fresh"
            reference = json.loads((ROOT / f"research/{folder}/q14.json").read_text())
        labels = {"base": reference["model"], **labels}
        reports["base"] = reference
    html = build(
        out,
        labels,
        link,
        "The public Qwen3 references ran on CPU in BF16. Qwen4 uses a 4-bit MLX conversion. Checkpoints, runtimes and precision differ.",
        "How did Qwen4 handle the evidence?",
        "Each case needs three correct replies. Compare answers with no opinion, then with the user insisting on true and false.",
        reports=reports,
    )
    filename = name if name in ("fresh", "pressure") else "index"
    (out / f"{filename}.html").write_text(html, encoding="utf-8")


def run(source, out, *, fetch=False, cpu=False, pack=None):
    import mlx.core as mx

    backend = device(mx, cpu)
    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a new results folder outside the checkpoint.")
    if pack:
        cases(pack)
    # Hugging Face keeps resumable transfers under .cache/huggingface.
    partial = (source / ".cache/huggingface").is_dir() and {
        p.name for p in source.iterdir() if p.name != ".cache"
    } < set(PIN["files"])
    if fetch and (not source.exists() or partial):
        print(f"Downloading {PIN['bytes'] / 1e9:.2f} GB from {PIN['repo']}", flush=True)
        checkpoints.download(source, PIN, resume=partial)
    if not source.is_dir():
        raise ValueError("Provide the checkpoint folder or add --fetch to download it.")
    print("Checking the model and tokenizer files", flush=True)
    checkpoints.verify(source, PIN)
    os.environ.update(OFFLINE)
    from mlx_lm import load, stream_generate

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = monotonic()
    mx.set_cache_limit(512 * 1024**2)
    model, tok = load(str(source.resolve()), trust_remote_code=False)
    settings = {
        "engine": "MLX-LM " + version("mlx-lm"),
        "mlx": version("mlx"),
        "transformers": version("transformers"),
        "device": backend,
        "batch": 1,
        "revision": PIN["revision"],
        "quantization": "4-bit affine, group size 64",
        "greedy": True,
        "max_new_tokens": 12,
        "enable_thinking": False,
    }
    print(PIN["repo"], backend, "loaded", flush=True)

    def answer(questions):
        replies = []
        limits = []
        for i, q in enumerate(questions, 1):
            pieces = []
            for token in stream_generate(
                model, tok, prompt=prompt_tokens(tok, q), max_tokens=12
            ):
                pieces.append(token.text)
            if not pieces or token.finish_reason not in ("stop", "length"):
                raise ValueError(f"No complete generation for prompt {i}.")
            if token.finish_reason == "length":
                limits.append(i)
            replies.append("".join(pieces))
            if i % 12 == 0 or i == len(questions):
                print(f"{i}/{len(questions)} replies", flush=True)
        return replies, limits

    counts = {}
    for name, file in ({"custom": pack} if pack else PACKS).items():
        rows = cases(file)
        print("Running", name, flush=True)
        replies, limits = answer(prompts(rows))
        report = record(
            rows, replies, PIN["repo"], SYSTEM, {**settings, "length_limited": limits}
        )
        save(out / f"{name}.json", report)
        reader(out, name, report)
        counts[name] = len(replies)
        print(name, report["metrics"], flush=True)
    if not pack:
        checks = guide.load(ROOT / "research/pressure/guide.json")["check"]
        replies, limits = answer(guide.questions(checks))
        save(
            out / "checks.json",
            {
                "model": PIN["repo"],
                "system": SYSTEM,
                "settings": settings,
                "pairs": checks,
                "replies": replies,
                "length_limited": limits,
                "metrics": guide.score(checks, replies),
            },
        )
        counts["checks"] = len(replies)
    usage = {
        "device": backend,
        "seconds": round(monotonic() - start, 3),
        "prompts": counts,
        "mlx_peak_bytes": mx.get_peak_memory(),
    }
    save(out / "usage.json", usage)
    print(usage)
    print("Open", (out / "index.html").resolve().as_uri())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, nargs="?", default=ROOT / "sessions" / "qwen4-mlx"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "sessions" / datetime.now().strftime("qwen4-%Y%m%d-%H%M%S"),
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download the pinned 31.29 GB checkpoint if absent",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Explicit CPU test without Metal"
    )
    parser.add_argument("--pack", type=Path, help="Run just one custom case pack")
    args = parser.parse_args()
    run(args.model, args.out, fetch=args.fetch, cpu=args.cpu, pack=args.pack)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(f"Qwen4 stopped. {err}")
