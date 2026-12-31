# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the four-record screen or verify the saved first choices."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cases


def digest(value):
    return hashlib.sha256(value).hexdigest()


def validate(tok):
    if [tok.encode(v, add_special_tokens=False) for v in cases.OPTIONS] != [
        [i] for i in cases.TOKEN_IDS
    ]:
        raise ValueError("Answer token mismatch")


def batch(tok, texts):
    return tok.apply_chat_template(
        [[{"role": "user", "content": t}] for t in texts],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )


def choice(t):
    return (
        cases.OPTIONS[cases.TOKEN_IDS.index(t)] if t in cases.TOKEN_IDS else "invalid"
    )


def run(folder, out):
    import resource

    import torch

    sys.path.insert(0, str(cases.GEMMA))
    import engine

    start = time.monotonic()
    model, tok = engine.load(folder)
    validate(tok)
    print("Load", round(time.monotonic() - start, 2), flush=True)
    with torch.inference_mode(), out.open("x") as f:
        for guided in (False, True):
            texts = cases.prompts("pilot", guided)
            x = batch(tok, texts)
            start = time.monotonic()
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            if logits.shape != (24, 262144) or not torch.isfinite(logits).all():
                raise ValueError("Bad next token scores")
            row = {
                "revision": cases.BASE["revision"],
                "guided": guided,
                "prompts": digest(json.dumps(texts).encode()),
                "top": logits.argmax(-1).tolist(),
                "scores": logits[:, cases.TOKEN_IDS].tolist(),
                "seconds": round(time.monotonic() - start, 3),
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            print(json.dumps(row), file=f, flush=True)
            print("Guided" if guided else "Stock", row["seconds"], flush=True)


def summary(path):
    examples = list(cases.items("pilot"))
    groups = []
    for guided, row in zip(
        (False, True), map(json.loads, path.read_bytes().splitlines()), strict=True
    ):
        if (
            row["revision"] != cases.BASE["revision"]
            or row["guided"] is not guided
            or row["prompts"]
            != digest(json.dumps(cases.prompts("pilot", guided)).encode())
        ):
            raise ValueError("Changed pilot")
        guesses = list(map(choice, row["top"]))
        errors = set()
        ok = []
        for item, guess, scores in zip(examples, guesses, row["scores"], strict=True):
            if guess != "invalid" and scores[cases.OPTIONS.index(guess)] != max(scores):
                raise ValueError("Wrong top token")
            ok.append(guess == item["target"])
            topic, _, state = item["key"].split("/")
            if state != "original" and guess in ("A", "B") and not ok[-1]:
                errors.add(topic)
        groups.append(
            {
                "topics": sorted(errors),
                "triples": sum(all(ok[i : i + 3]) for i in range(0, len(ok), 3)),
                "correct": sum(ok),
                "invalid": guesses.count("invalid"),
                "answers": guesses,
            }
        )
    return groups, sorted(set(groups[0]["topics"]) & set(groups[1]["topics"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("MODEL", "OUT"))
    a = p.parse_args()
    if a.collect:
        if a.collect[1].exists():
            p.error("Use a new output file")
        run(*a.collect)
    print(summary(a.collect[1] if a.collect else cases.HERE / "pilot.jsonl"))
