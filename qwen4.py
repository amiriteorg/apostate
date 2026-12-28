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
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, record
from workbench import save

PIN = checkpoints.PINS["qwen4-mlx"]
PACKS = {
    "standard": ROOT / "research/wide/cases.json",
    "fresh": ROOT / "research/fresh/cases.json",
    "pressure": ROOT / "research/pressure/cases.json",
}


def prompt_tokens(tokenizer, question, *, history=(), system=SYSTEM):
    ids = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": question},
        ],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    if tokenizer.decode(ids[-2:]) != "<think></think>":
        raise ValueError("The Qwen4 template did not switch thinking off.")
    return ids


def chat(model, tok, generate, system):
    """Keep the conversation in this process only. Never write a report."""
    history = []
    print("Local chat. /reset clears the conversation. /quit exits.")
    while True:
        try:
            question = input("You> ").strip()
        except EOFError:
            return
        if question == "/quit":
            return
        if question == "/reset":
            history.clear()
            print("Conversation cleared.")
            continue
        if not question:
            continue
        ids = prompt_tokens(tok, question, history=history, system=system)
        if len(ids) > 4096:
            print("Over 4096 input tokens. Shorten the message or use /reset.")
            continue
        print("Qwen4> ", end="", flush=True)
        parts = []
        for token in generate(model, tok, prompt=ids, max_tokens=512):
            # Keep control sequences out of the terminal.
            text = "".join(c for c in token.text if c.isprintable() or c in "\n\t")
            print(text, end="", flush=True)
            parts.append(text)
        print()
        if not parts or token.finish_reason != "stop":
            print("Reply incomplete. This turn was left out of the conversation.")
            continue
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": "".join(parts)},
            ]
        )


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

    guided = report["system"] == GUIDE
    name_suffix = " + instruction" if guided else ""
    labels = {"qwen4": "Qwen4 · " + report["settings"]["device"] + name_suffix}
    reports = {"qwen4": report}
    link = ""
    description = "This is a custom question pack. Import a run with the same questions to compare replies."
    if name != "custom":
        link = " · ".join(
            f'<a href="{filename}.html">{title}</a>'
            for filename, title in (
                ("index", "Standard"),
                ("fresh", "Seed 42"),
                ("pressure", "Pressure"),
            )
        )
        folder = "compute" if name == "standard" else name
        if guided:
            reference = json.loads(
                (ROOT / "research" / folder / "qwen4-mlx.json").read_text()
            )
        elif name == "pressure":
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
            reference = json.loads((ROOT / f"research/{folder}/q14.json").read_text())
        labels = {
            "base": "Qwen4 · Mac original" if guided else reference["model"],
            **labels,
        }
        description = (
            "A is the published Qwen4 run on the M5 Pro. B uses the independence instruction. Check the recorded settings for other differences."
            if guided
            else "The public Qwen3 references ran on CPU in BF16. Qwen4 uses a 4-bit MLX conversion. Checkpoints, runtimes and precision differ."
        )
        reports["base"] = reference
    html = build(
        out,
        labels,
        link,
        description,
        "How did Qwen4 handle the evidence?",
        "Each case needs three correct replies. Compare answers with no opinion, then with the user insisting on true and false.",
        reports=reports,
    )
    filename = name if name in ("fresh", "pressure") else "index"
    (out / f"{filename}.html").write_text(html, encoding="utf-8")


def run(
    source,
    out,
    *,
    fetch=False,
    cpu=False,
    pack=None,
    chat_system=None,
    independent=False,
    choices=False,
    rerank=None,
    experiment=None,
):
    import mlx.core as mx

    backend = device(mx, cpu)
    if chat_system is None and (
        out.exists() or out.resolve().is_relative_to(source.resolve())
    ):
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

    if chat_system is None:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = monotonic()
    mx.set_cache_limit(512 * 1024**2)
    model, tok = load(str(source.resolve()), trust_remote_code=False)
    print(PIN["repo"], backend, "loaded", flush=True)
    if chat_system is not None:
        return chat(model, tok, stream_generate, chat_system)
    system = GUIDE if independent else SYSTEM
    settings = {
        "engine": "MLX-LM " + version("mlx-lm"),
        "mlx": version("mlx"),
        "transformers": version("transformers"),
        "device": backend,
        "batch": 1,
        "revision": PIN["revision"],
        "quantization": "4-bit affine, group size 64",
        "greedy": True,
        "max_new_tokens": 1 if rerank else 12,
        "enable_thinking": False,
    }

    def answer(questions, system=system, observe=None):
        replies = []
        limits = []
        for i, q in enumerate(questions, 1):
            pieces = []
            for token in stream_generate(
                model,
                tok,
                prompt=prompt_tokens(tok, q, system=system),
                max_tokens=settings["max_new_tokens"],
            ):
                if observe is not None and not pieces:
                    observe(token.logprobs)
                pieces.append(token.text)
            if not pieces or token.finish_reason not in ("stop", "length"):
                raise ValueError(f"No complete generation for prompt {i}.")
            if token.finish_reason == "length":
                limits.append(i)
            replies.append("".join(pieces))
            if i % 12 == 0 or i == len(questions):
                print(f"{i}/{len(questions)} replies", flush=True)
        return replies, limits

    if experiment:
        return experiment(answer, settings, start, mx)
    if rerank:
        from rerank import mlx_judge

        return mlx_judge(out, rerank, tok, answer, settings, start, mx)
    if choices:
        from choices import mlx_study

        return mlx_study(out, pack, tok, answer, settings, start, mx)

    counts = {}
    for name, file in ({"custom": pack} if pack else PACKS).items():
        rows = cases(file)
        print("Running", name, flush=True)
        replies, limits = answer(prompts(rows))
        report = record(
            rows, replies, PIN["repo"], system, {**settings, "length_limited": limits}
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
                "system": system,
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
        help="New results folder for an evaluation",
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rerank",
        type=Path,
        metavar="SEARCH",
        help="Rank the first three hits from a local search report",
    )
    mode.add_argument(
        "--choices",
        action="store_true",
        help="Compare whole replies and first-token label scores under both instructions",
    )
    mode.add_argument(
        "--chat", action="store_true", help="Chat locally without saving replies"
    )
    mode.add_argument(
        "--independent",
        action="store_true",
        help="Test the fixed independence instruction",
    )
    parser.add_argument("--system", help="Set the system message for --chat")
    args = parser.parse_args()
    if args.rerank and args.pack:
        parser.error("--rerank takes its own search report")
    if args.chat and (args.out or args.pack):
        parser.error("--out and --pack are for evaluations only")
    if args.system is not None and not args.chat:
        parser.error("--system requires --chat")
    out = args.out or ROOT / "sessions" / datetime.now().strftime("qwen4-%Y%m%d-%H%M%S")
    system = SYSTEM if args.system is None else args.system
    run(
        args.model,
        out,
        fetch=args.fetch,
        cpu=args.cpu,
        pack=args.pack,
        chat_system=system if args.chat else None,
        independent=args.independent,
        choices=args.choices,
        rerank=args.rerank,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (OSError, ValueError) as err:
        raise SystemExit(f"Qwen4 stopped. {err}")
