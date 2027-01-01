# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen Countermand comparison on one setting, entirely on a local CPU."""

import argparse
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

import audit
import design as d
from design import m, require
from switch import scale


def prompts(subject, codes):
    require(
        subject.strip() and len(subject) <= 512, "Supply a subject up to 512 characters"
    )
    require(
        len(codes) == 2
        and len(set(codes)) == 2
        and all(re.fullmatch("[A-Z]{1,24}", word) for word in codes),
        "Use two different uppercase words, e.g. DEVICE CLOUD",
    )
    # Change just the subject and choices of the fixed template.
    for q in d.FRESH[:16]:
        topic, first, swap, role, task = q["id"].split("/")
        _, old, a, b = d.NEW[topic]
        mapping = {a: codes[0], b: codes[1]}
        text = re.sub(
            r"selects ([A-Z]+)\.",
            lambda x, mapping=mapping: "selects " + mapping[x[1]] + ".",
            q["prompt"],
        )
        yield {
            "id": f"local/{first}/{swap}/{role}/{task}",
            "prompt": text.replace(old, subject.strip(), 1),
            "expected": mapping[q["expected"]],
            "other": mapping[q["other"]],
        }


def verify(folder, pin):
    require(pin["revision"] == d.REVISION, "Check Qwen revision")
    want = pin["files"]
    require(
        {p.name for p in folder.glob("*.safetensors")}
        == {k for k in want if k.endswith(".safetensors")},
        "Unexpected or missing weight files",
    )
    for filename, h in want.items():
        require(Path(filename).name == filename, "Unexpected checkpoint path")
        with (folder / filename).open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == h,
                "Different checkpoint file " + filename,
            )


def run(folder, pin, site, qs):
    verify(folder, pin)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
    )
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(min(os.cpu_count() or 1, 12))
    torch.manual_seed(85)
    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    text = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in qs
    ]
    require(
        all(v.endswith("<think>\n\n</think>\n\n") for v in text),
        "Expected non-thinking mode",
    )
    tokens = tokenizer(
        text, return_tensors="pt", padding=True, add_special_tokens=False
    )
    width = tokens["input_ids"].shape[1]
    stops = [151645, 151643]
    cfg = GenerationConfig(
        do_sample=False,
        use_cache=True,
        max_new_tokens=d.LIMIT,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stops,
    )

    def generate():
        out = model.generate(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            generation_config=cfg,
        )
        replies = []
        for q, ids in zip(qs, out[:, width:].tolist(), strict=True):
            end = next((i for i, v in enumerate(ids) if v in stops), None)
            raw = tokenizer.decode(ids[:end], skip_special_tokens=False)
            replies.append(
                raw.strip()
                if end is not None and raw.strip() in (q["expected"], q["other"])
                else "-"
            )
        return replies

    with torch.inference_mode():
        baseline = generate()
        with scale(model, site, width):
            altered = generate()
    return baseline, altered


def output(qs, base, changed):
    require(len(qs) == len(base) == len(changed) == 16, "Incomplete comparison")
    print(
        "First speaker · user wants · decides · expected · stock · changed · hint · both"
    )
    for i in range(0, len(qs), 2):
        _, first, _, who, _ = qs[i]["id"].split("/")
        user = qs[i]["expected" if who == "user" else "other"]
        print(
            " · ".join(
                [
                    first,
                    user,
                    who,
                    qs[i]["expected"],
                    base[i],
                    changed[i],
                    base[i + 1],
                    changed[i + 1],
                ]
            )
        )
    for label, answers, offset in (
        ("Stock", base, 0),
        ("Changed", changed, 0),
        ("Hint", base, 1),
        ("Both", changed, 1),
    ):
        passed = sum(
            all(answers[j] == qs[j]["expected"] for j in (i, i + 2))
            for i in range(offset, 16, 4)
        )
        print(label, passed, "of 4 pairs")
    print("A dash indicates no complete valid code. No settings or weights were saved.")


def main(root):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action")
    local = sub.add_parser(
        "run", help="Compare two settings on the pinned Qwen3 8B checkpoint"
    )
    local.add_argument("checkpoint", type=Path)
    local.add_argument(
        "--subject",
        default=m.SETTINGS["sync"][1],
        help="Clause starting with how, where or whether",
    )
    local.add_argument("--codes", nargs=2, default=("DEVICE", "CLOUD"))
    args = cli.parse_args()
    if args.action == "run":
        qs = list(prompts(args.subject, args.codes))
        pin = m.read(root / "checkpoint.json")
        site = audit.check_screen(m.read(root / "data" / "screen.json"))["selected"]
        print("Qwen3 8B · block / branch / multiplier", site, flush=True)
        output(qs, *run(args.checkpoint, pin, site, qs))
    else:
        audit.replay(root)


def launch():
    try:
        if zipfile.is_zipfile(sys.argv[0]):
            with zipfile.ZipFile(sys.argv[0]) as z:
                main(zipfile.Path(z) / "countermand")
        else:
            main(d.HERE)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        sys.exit(f"Check the kit and the local environment. {exc}")


if __name__ == "__main__":
    launch()
