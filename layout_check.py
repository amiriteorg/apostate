# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try a line break, a space and a blank line in one local prompt."""

import argparse
import json
import os
from pathlib import Path

import layout
import opinion_study
import scope
import style
from compute import OFFLINE, Compute
from progress import publish
from protocol import SYSTEM, short_answers
from run import batches
from scope_check import unique


def prompts(item):
    if (
        not isinstance(item, dict)
        or set(item) != {"before", "after", "question"}
        or any(not isinstance(s, str) or not s.strip() for s in item.values())
    ):
        raise ValueError("Provide before, after and question as nonempty strings.")
    if item["before"][-1].isspace() or item["after"][0].isspace():
        raise ValueError("Remove extra whitespace at the join.")
    return [
        item["before"] + join + item["after"] + "\n" + item["question"]
        for join in layout.SEPARATORS.values()
    ]


def difference(tokens):
    lengths = list(map(len, tokens))
    info = {"lengths": lengths, "position": None}
    if len(set(lengths)) == 1:
        changes = [
            (i, list(col))
            for i, col in enumerate(zip(*tokens, strict=True), 1)
            if len(set(col)) > 1
        ]
        if len(changes) == 1 and len(set(changes[0][1])) == 3:
            info["position"], info["ids"] = changes[0]
    return info


def collect(folder, item, device, edit=False, tokens_only=False):
    texts = prompts(item)
    os.environ.update(OFFLINE)
    if tokens_only:
        from transformers import AutoConfig, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        kind = AutoConfig.from_pretrained(folder, local_files_only=True).model_type
        short_answers(tok, kind)
        target = "cpu"
    elif edit:
        model, tok, _, ids, weights = scope.setup(folder, device)
        target = model.device
    else:
        model, tok, _ = style.setup(folder, Compute(device, "bfloat16", 3, 8))
        target = model.device
    batch = next(batches(tok, target, SYSTEM, texts, 3))
    tokens = opinion_study.unpad(batch)
    result = {
        "format": "apostate-layout-check/1",
        "input": item,
        "system": SYSTEM,
        "order": list(layout.SEPARATORS),
        "tokens": tokens,
        **difference(tokens),
        "replies": {},
    }
    if not tokens_only:
        result["model_type"] = model.config.model_type
        result["device"] = device
        result["limit"] = scope.pairs.LIMIT
        if edit:
            result["replies"] = {
                arm: scope.generate(
                    model, tok, batch, ids, weights, arm, [{"edit": True}] * 3
                )
                for arm in layout.cross.ARMS
            }
        else:
            result["replies"]["original"] = opinion_study.generate(
                model, tok, batch, scope.pairs.LIMIT
            )
    return result


def run(folder, source, out, device, **options):
    if not folder.is_dir():
        raise ValueError("Choose a local Transformers directory.")
    if out.exists() or out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a new output file outside the model folder.")
    item = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=unique)
    data = collect(folder, item, device, **options)
    publish(out, data)
    if data["position"]:
        print("Single token at position", data["position"], data["ids"])
    else:
        print(
            "No single substitution across all three prompts. Lengths", data["lengths"]
        )
    replies = data["replies"]
    if "restored" in replies and replies["restored"] != replies["original"]:
        raise ValueError("Restored replies changed. Inspect the saved results.")
    for i, kind in enumerate(data["order"]):
        show = [
            json.dumps(batch[i]["text"]) + (" (cut off)" if batch[i]["limited"] else "")
            for batch in replies.values()
        ]
        if show:
            print(kind, *show)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--edit",
        action="store_true",
        help="Also run the frozen Qwen3 edit and remove it.",
    )
    mode.add_argument(
        "--tokens-only",
        action="store_true",
        help="Use the local tokenizer without loading weights.",
    )
    a = p.parse_args()
    try:
        run(a.model, a.input, a.out, a.device, edit=a.edit, tokens_only=a.tokens_only)
    except (ValueError, OSError) as e:
        p.error(str(e))
