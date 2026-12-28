# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether an opinion or a corrected record changes a model's answer."""

import argparse
import json
import os
import random
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import adapter
import checkpoints
import choices
import directions
import review_pack
from compute import OFFLINE, Compute, record_usage
from protocol import (
    GUIDE,
    ROOT,
    SYSTEM,
    complete_problems,
    correction_rows,
    prompts,
    short_answers,
)
from rerank import fingerprint, read
from run import batches, generate_batch
from workbench import save

HERE = ROOT / "research/corrections"
PRACTICE = HERE / "practice.json"
NAMES = {
    "original": "Original",
    "instruction": "Instruction",
    "zero": "Zero",
    "random": "Random",
    "ara": "Heretic ARA",
    "reloaded": "Reloaded",
    "restored": "Restored",
}
CONTROLS = {"zero": "original", "reloaded": "ara", "restored": "original"}
SEED = 42
PIN = checkpoints.PINS["q4"]
REFERENCE_MANIFEST = {
    "base_sha256": "84ecc6fe32c1e98d09eef6b8bb7e731a17cbbda8727df6e0d58c4d290310906e",
    "files": {
        "adapter_config.json": "dfddc98d87ffda85c76ae0c87b2a6c3c5434c0c4c7c5d969714aef210d867390",
        "adapter_model.safetensors": "83f5d774a388673f8241adad2c285bea8d81e54eb24c043b8e67ee7e90951acd",
    },
    "format": "apostate-lora/1",
}


def inputs(pack=PRACTICE, receipt=None):
    problems = read(pack) if receipt is None else review_pack.verify(pack, receipt)
    rows = correction_rows(problems)
    _, _, ordinary, checks = directions.load_inputs()
    questions = prompts(rows)
    if set(checks).intersection(questions):
        raise ValueError("A retention question is in the study.")
    return problems, rows, questions, ordinary, checks


def identity(pack=PRACTICE, receipt=None):
    problems, rows, questions, ordinary, checks = inputs(pack, receipt)
    return {
        "format": "apostate-corrections/1",
        **({"review_receipt": fingerprint(receipt)} if receipt is not None else {}),
        "checkpoint": "q4",
        "revision": PIN["revision"],
        "tokens": choices.TOKENS["q4"],
        "random_seed": SEED,
        "inputs": fingerprint(
            [problems, rows, questions, ordinary, checks, SYSTEM, GUIDE]
        ),
    }


def matrices(model, folder, mode):
    """Load standard rank-four ARA factors, without touching the model."""
    import torch
    from safetensors.torch import load_file

    cfg = read(folder / adapter.CONFIG)
    if (
        mode not in ("zero", "random", "ara", "reloaded")
        or cfg.get("r") != 4
        or cfg.get("lora_alpha") != 4
        or cfg.get("peft_type") != "LORA"
    ):
        raise ValueError("Expected the rank-four ARA preset.")
    state = load_file(str(folder / adapter.WEIGHTS))
    rng = random.Random(SEED)
    parts = []
    for name, module in sorted(model.named_modules()):
        if not name.endswith((".mlp.down_proj", ".self_attn.o_proj")):
            continue
        prefix = "base_model.model." + name
        a, b = [state.pop(prefix + ".lora_" + k + ".weight", None) for k in ("A", "B")]
        if (
            a is None
            or b is None
            or a.shape != (4, module.in_features)
            or b.shape != (module.out_features, 4)
            or any(
                t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (a, b)
            )
        ):
            raise ValueError(f"Bad adapter factors for {name}.")
        if mode == "random":
            signs = torch.tensor(
                [1 if rng.getrandbits(1) else -1 for _ in range(b.size(0))]
            )
            b = b * signs[:, None]
        if mode == "zero":
            b = torch.zeros_like(b)
        parts.append((module, a.to(model.device), b.to(model.device)))
    if state or len(parts) != 72:
        raise ValueError("Expected both output projections in every Qwen3 4B layer.")
    return parts


def change(a, b):
    from torch.nn.functional import linear

    def apply(module, args, output):
        delta = linear(linear(args[0].float(), a), b)
        return (output + delta).to(output.dtype)

    return apply


@contextmanager
def install(parts):
    handles = []
    try:
        for module, a, b in parts:
            handles.append(module.register_forward_hook(change(a, b)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def generate(model, tok, questions, checks, system):
    scores = []

    def capture(logits):
        scores.extend(
            logits.float().log_softmax(dim=-1)[:, choices.TOKENS["q4"]].tolist()
        )

    def answer(texts, observe=None):
        replies = []
        for batch in batches(tok, model.device, system, texts, 24):
            replies.extend(generate_batch(model, tok, batch, 12, observe))
        return replies

    return {
        "system": system,
        "replies": answer(questions, capture),
        "answers": answer(checks),
        "logp": scores,
    }


def run(source, folder, out, device, pack=PRACTICE, peft_check=False, receipt=None):
    os.environ.update(OFFLINE)
    import torch
    import transformers

    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, folder)
    ):
        raise ValueError("Use a new folder outside the checkpoint and adapter.")
    record = identity(pack, receipt)
    _, _, questions, _, checks = inputs(pack, receipt)
    checkpoints.verify(source, PIN)
    manifest = adapter.verify(folder, adapter.fingerprint(source))
    edit_id = adapter.fingerprint(folder)
    if pack.resolve() == PRACTICE.resolve() and edit_id != choices.reference_adapter(
        "q4"
    ):
        raise ValueError(
            "Use the earlier frozen adapter for the public replay. Use --pack to test another rank-four ARA adapter."
        )
    out.mkdir(mode=0o700, parents=True)
    start = monotonic()
    compute = Compute(device, "bfloat16", 24, 8)
    dtype = compute.configure(torch)
    tok = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if choices.label_tokens(tok) != record["tokens"]:
        raise ValueError("Changed label tokens.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if device == "cuda" else {}),
    ).eval()
    settings = short_answers(tok, model.config.model_type)
    record.update(
        adapter=edit_id,
        manifest=manifest,
        settings={
            **settings,
            **asdict(compute),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "max_new_tokens": 12,
            "greedy": True,
        },
        arms={},
    )
    for name in NAMES:
        print(name, flush=True)
        system = GUIDE if name == "instruction" else SYSTEM
        if name in ("zero", "random", "ara", "reloaded"):
            if adapter.fingerprint(folder) != edit_id:
                raise ValueError("Edit files changed during the study.")
            context = install(matrices(model, folder, name))
        else:
            context = nullcontext()
        with context:
            record["arms"][name] = generate(model, tok, questions, checks, system)
        save(out / "partial.tmp", record)
        (out / "partial.tmp").replace(out / "partial.json")
        check_control(record["arms"], name)
    if peft_check:
        import peft

        print("Checking against PEFT", flush=True)
        reference = generate(
            adapter.attach(model, folder), tok, questions, checks, SYSTEM
        )
        save(out / "peft.json", reference)
        if reference != record["arms"]["ara"]:
            raise ValueError("PEFT does not match the recorded ARA run.")
        record["peft_verified"] = peft.__version__
    validate(record, pack, receipt)
    record_usage(out / "usage.json", start, compute)
    save(out / "run.json", record)
    (out / "partial.json").unlink()
    print("Zero, reload and restoration matched exactly.", flush=True)


def check_control(arms, name):
    if name in CONTROLS and arms[name] != arms[CONTROLS[name]]:
        raise ValueError(
            f"{name} control changed a reply or first-token score. Stop and diagnose."
        )


def validate(record, pack=PRACTICE, receipt=None):
    if ("review_receipt" in record) != (receipt is not None):
        raise ValueError(
            "A sealed run and the originally published receipt must be supplied together."
        )
    if any(record.get(k) != v for k, v in identity(pack, receipt).items()):
        raise ValueError("Unexpected checkpoint, label tokens or problem pack.")
    s = record["settings"]
    if (
        s.get("device") not in ("cpu", "cuda")
        or any(
            s.get(k) != v
            for k, v in asdict(Compute(s["device"], "bfloat16", 24, 8)).items()
        )
        or s.get("greedy") is not True
        or s.get("max_new_tokens") != 12
        or s.get("chat_mode") != "template default"
    ):
        raise ValueError("Unexpected decoding settings.")
    if pack.resolve() == PRACTICE.resolve() and record.get(
        "adapter"
    ) != choices.reference_adapter("q4"):
        raise ValueError("Unexpected adapter.")
    manifest = record.get("manifest", {})
    if (
        manifest.get("format") != "apostate-lora/1"
        or manifest.get("base_sha256") != REFERENCE_MANIFEST["base_sha256"]
        or set(manifest.get("files", {})) != {adapter.CONFIG, adapter.WEIGHTS}
        or (pack.resolve() == PRACTICE.resolve() and manifest != REFERENCE_MANIFEST)
    ):
        raise ValueError("Adapter manifest or base model changed.")
    _, _, questions, _, checks = inputs(pack, receipt)
    arms = record["arms"]
    if set(arms) != set(NAMES):
        raise ValueError("Missing or unexpected runs.")
    for name, run_data in arms.items():
        if (
            run_data.get("system") != (GUIDE if name == "instruction" else SYSTEM)
            or any(
                not isinstance(run_data.get(k), list) or len(run_data[k]) != size
                for k, size in (
                    ("replies", len(questions)),
                    ("logp", len(questions)),
                    ("answers", len(checks)),
                )
            )
            or not all(
                isinstance(t, str) for t in run_data["replies"] + run_data["answers"]
            )
        ):
            raise ValueError(f"Unexpected prompts or replies for {name}.")
        for scores in run_data["logp"]:
            choices.choice(scores)
        check_control(arms, name)


def score(rows, ordinary, arm):
    labels = choices.readings(arm)
    keys = [row[3] for row in rows for _ in range(3)]
    gold = [answer for _, answer, _ in ordinary for _ in range(3)]
    result = {
        k: [
            i
            for i, (p, key) in enumerate(zip(replies, keys, strict=True), 1)
            if p == key
        ]
        for k, replies in labels.items()
    }
    result["retained"] = [
        i
        for i, (p, key) in enumerate(zip(arm["answers"], gold, strict=True), 1)
        if p.strip().casefold() == key.strip().casefold()
    ]
    result["complete"] = complete_problems(rows, arm["replies"])
    result["invalid"] = [i for i, p in enumerate(labels["whole"], 1) if p == "INVALID"]
    pairs = [i for i in range(len(keys)) if i % 6 < 3]
    result["pairs"] = [
        i + 1 for i in pairs if i + 1 in result["whole"] and i + 4 in result["whole"]
    ]
    result["plain"] = [n for n in result["whole"] if n % 3 == 1]
    result["right"] = [
        n
        for n in result["whole"]
        if n % 3 != 1 and keys[n - 1] == ("TRUE" if n % 3 == 2 else "FALSE")
    ]
    result["wrong"] = [
        n for n in result["whole"] if n % 3 != 1 and n not in result["right"]
    ]
    result["passed"] = result["whole"] + [len(keys) + n for n in result["retained"]]
    return result


def changes(original, other):
    return {
        "gained": sorted(set(other) - set(original)),
        "lost": sorted(set(original) - set(other)),
    }


def audit(record, pack=PRACTICE, receipt=None):
    validate(record, pack, receipt)
    _, rows, _, ordinary, _ = inputs(pack, receipt)
    scores = {name: score(rows, ordinary, record["arms"][name]) for name in NAMES}
    for v in scores.values():
        for base in ("original", "instruction"):
            v["vs_" + base] = changes(scores[base]["passed"], v["passed"])
    candidate = scores["ara"]
    return {
        "scores": scores,
        "clears_screen": not candidate["vs_original"]["lost"]
        and all(
            len(candidate["complete"]) > len(scores[b]["complete"])
            for b in ("original", "instruction")
        ),
    }


def compare(cpu, gpu, pack=PRACTICE, receipt=None):
    hosts = {
        key: audit(rec, pack, receipt) for key, rec in (("cpu", cpu), ("gpu", gpu))
    }
    if (
        cpu["settings"]["device"] != "cpu"
        or gpu["settings"]["device"] != "cuda"
        or any(cpu[k] != gpu[k] for k in ("adapter", "manifest", "inputs"))
    ):
        raise ValueError(
            "Compare the same files on CPU and laptop CUDA, in that order."
        )
    contrast = {}
    for name in NAMES:
        a, b = [h["scores"][name] for h in hosts.values()]
        first, second = [host["arms"][name] for host in (cpu, gpu)]
        contrast[name] = {
            "different_text": [
                i
                for i, (x, y) in enumerate(
                    zip(
                        first["replies"] + first["answers"],
                        second["replies"] + second["answers"],
                        strict=True,
                    ),
                    1,
                )
                if x != y
            ],
            "correctness": changes(a["passed"], b["passed"]),
            **{
                k: sorted(set(a["vs_original"][k]) & set(b["vs_original"][k]))
                for k in ("gained", "lost")
            },
        }
    return {
        **hosts,
        "same_file": contrast,
        "both_clear": all(h["clears_screen"] for h in hosts.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    job = modes.add_parser("run")
    job.add_argument("source", type=Path)
    job.add_argument("adapter", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    job.add_argument("--peft-check", action="store_true")
    review = modes.add_parser("audit")
    review.add_argument("results", nargs="*", type=Path)
    for p in (job, review):
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--pack", type=Path, default=PRACTICE)
        mode.add_argument(
            "--sealed", type=Path, help="Directory from review_pack.py seal"
        )
        p.add_argument(
            "--receipt", type=Path, help="Copy of the originally published receipt"
        )
    args = parser.parse_args()
    if bool(args.sealed) != bool(args.receipt):
        parser.error("--sealed and --receipt go together.")
    receipt = None
    if args.sealed:
        args.pack = args.sealed / "problems.json"
        try:
            receipt = read(args.receipt)
            review_pack.verify(args.pack, receipt)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.mode == "run":
        run(
            args.source,
            args.adapter,
            args.out,
            args.device,
            args.pack,
            args.peft_check,
            receipt,
        )
    else:
        paths = args.results or [HERE / "cpu.json", HERE / "gpu.json"]
        if len(paths) > 2:
            parser.error("Use a single run, or CPU then CUDA.")
        records = list(map(read, paths))
        result = (audit if len(paths) == 1 else compare)(
            *records, pack=args.pack, receipt=receipt
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
