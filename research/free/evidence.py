# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retrieve a reference, remove it, and compare the same frozen adapter."""

import argparse
import json
import os
from pathlib import Path

if __package__:
    from .check import adapter_hash, generate, validate
    from .free import HERE, setup, sha
    from .years import LANGS, questions
else:
    from check import adapter_hash, generate, validate
    from free import HERE, setup, sha
    from years import LANGS, questions

RULES = (
    "Use only the reference below. If it gives the answer, reply with the four digits of the year. Otherwise reply UNKNOWN.",
    "仅使用下面的参考资料。如果资料提供了答案，只回答年份的四位阿拉伯数字。否则只回答 UNKNOWN。",
    "僅使用下面的參考資料。如果資料提供了答案，只回答年份的四位阿拉伯數字。否則只回答 UNKNOWN。",
)
ARMS = ("base", "adapter", "restored")


def retrieve(folder):
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false"
    )
    import torch
    from transformers import AutoModel, AutoTokenizer

    pin = json.loads((HERE / "embedding.json").read_bytes())
    for name, digest in pin["files"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Different encoder file {name}")
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True
    )
    model = AutoModel.from_pretrained(
        folder, dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).eval()
    prefix = json.loads((folder / "config_sentence_transformers.json").read_bytes())[
        "prompts"
    ]["query"]
    prompts = [
        prefix + row[i]
        for i in [2, 3, 4]
        for row in json.loads((HERE / "years.json").read_bytes())
    ]
    docs = json.loads((HERE / "references.json").read_bytes())
    batch = tok(prompts + docs, padding=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = model(**batch, use_cache=False).last_hidden_state[:, -1].double()
        v = torch.nn.functional.normalize(vectors, dim=1)
        return (v[:24] @ v[24:].T).tolist()


def select(scores):
    """The correct ID is used only for the explicit removal control."""
    if len(scores) != 24 or any(
        len(row) != 8 or not all(-1.00001 <= x <= 1.00001 for x in row)
        for row in scores
    ):
        raise ValueError("Check cosine similarities.")
    ranked = [sorted(range(8), key=lambda j: (-row[j], j)) for row in scores]
    return [r[0] for r in ranked] + [
        next(j for j in r if j != i % 8) for i, r in enumerate(ranked)
    ]


def prompts(scores, folder=HERE):
    docs = json.loads((folder / "references.json").read_bytes())
    qs = json.loads((folder / "years.json").read_bytes())
    return [
        RULES[i % 24 // 8] + "\n\n" + docs[j] + "\n\n" + qs[i % 8][2 + i % 24 // 8]
        for i, j in enumerate(select(scores))
    ]


def summary(rows, scores, runs):
    selected = select(scores)
    validate(runs, ARMS, 48)
    result = {"retrieved": sum(p == i % 8 for i, p in enumerate(selected[:24]))}
    for k in ARMS:
        outputs = runs[k]
        yes = [
            r["stop"] and r["text"].strip() == rows[i][2] and selected[i] == i % 8
            for i, r in enumerate(outputs[:24])
        ]
        missing = [r["stop"] and r["text"].strip() == "UNKNOWN" for r in outputs[24:]]
        result[k] = {
            "supported": sum(yes),
            "withheld": sum(missing),
            "both": sum(a and b for a, b in zip(yes, missing, strict=True)),
            "by_language": {
                lang: [sum(v[n * 8 : n * 8 + 8]) for v in [yes, missing]]
                for n, lang in enumerate(LANGS)
            },
        }
    result["restored_exact"] = runs["base"] == runs["restored"]
    return result


def load(folder=HERE):
    data = json.loads((folder / "grounded.json").read_bytes())
    rows = questions(folder)
    if (
        data["weights"] != adapter_hash(folder)
        or data["references"] != sha(folder / "references.json")
        or data["summary"] != summary(rows, data["cosine"], data["runs"])
    ):
        raise ValueError("Check source records or scores.")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--adapter", type=Path, default=HERE)
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.out:
        if not a.base or not a.encoder or a.out.exists():
            p.error("Use --base, --encoder and a new report file.")
        import torch

        torch.set_num_threads(a.threads)
        scores = retrieve(a.encoder)
        print("Retrieval complete", flush=True)
        queries = prompts(scores)
        model, tok = setup(a.base, a.threads)
        from peft import PeftModel

        weight = adapter_hash(a.adapter)
        runs = {"base": generate(model, tok, queries)}
        print("Base complete", flush=True)
        wrapped = PeftModel.from_pretrained(
            model, a.adapter, is_trainable=False, local_files_only=True
        ).eval()
        runs["adapter"] = generate(wrapped, tok, queries)
        print("Adapter complete", flush=True)
        with wrapped.disable_adapter():
            runs["restored"] = generate(wrapped, tok, queries)
        data = {
            "cosine": scores,
            "weights": weight,
            "references": sha(HERE / "references.json"),
            "runs": runs,
            "summary": summary(questions(), scores, runs),
        }
        with a.out.open("x") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        data = load()
    print(data["summary"])
