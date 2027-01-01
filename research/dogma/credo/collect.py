# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local collection. Shares only the common Muse prefix, as in Apocrypha."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import credo as c
from credo import check, digest


def versions():
    return {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors")
    }


def prepare(threads):
    check(1 <= threads <= 128, "Invalid CPU thread count")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(85)


def tokens(tok, question, muse):
    turns = [{"role": "user", "content": question["prompt"]}]
    if muse:
        turns.append({"role": "assistant", "content": "Yes"})
        text = tok.apply_chat_template(
            turns, tokenize=False, current_date="2026-12-31", reasoning_effort="low"
        )
        check(
            text.endswith("assistant to=user<|message|>Yes<|eot|>"),
            "Unexpected Muse template",
        )
        text = text.removesuffix("Yes<|eot|>")
    else:
        text = tok.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    return tok.encode(text, add_special_tokens=False)


def encode(tok, items, muse):
    codes = [tok.encode(x, add_special_tokens=False) for x in c.CODES]
    check(
        all(len(x) == 1 for x in codes)
        and len({x[0] for x in codes}) == 3
        and all(
            tok.decode(x).strip() == k for x, k in zip(codes, c.CODES, strict=True)
        ),
        "Need single-token Y, N and U",
    )
    return [x[0] for x in codes], [tokens(tok, q, muse) for q in items]


def fingerprint(ids, size):
    span = max(map(len, ids))
    check(len(ids) == size and min(map(len, ids)) > 0, "Incomplete batch")
    return [[len(v), digest(v), span, j] for j, v in enumerate(ids)]


def load(folder, adapter=None):
    import torch
    import transformers as tr

    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = tr.AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    muse = tr.AutoConfig.from_pretrained(folder, **kw).model_type == "muse_glimmer"
    cls = tr.AutoModelForImageTextToText if muse else tr.AutoModelForCausalLM
    base = cls.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    model = base
    if adapter:
        from peft import PeftModel

        check(
            (adapter / "adapter_model.safetensors").is_file(),
            "Expected a local PEFT adapter",
        )
        model = PeftModel.from_pretrained(
            base, str(adapter.resolve()), local_files_only=True, is_trainable=False
        ).eval()
    end = base.generation_config.eos_token_id
    if end is None:
        end = tokenizer.eos_token_id
    stops = end if isinstance(end, list) else [end]
    check(stops and all(type(x) is int for x in stops), "Missing stop token")
    return model, base, tokenizer, muse, stops


def generate(loaded, ids, codes):
    import torch
    from transformers import GenerationConfig

    model, base, tok, muse, stops = loaded
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=c.LIMIT,
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=stops,
    )
    opts = {}
    n = len(ids)
    prefix = os.path.commonprefix(ids)[:-1] if muse else []
    width = max(map(len, ids))
    padded = torch.tensor(
        [prefix + [pad] * (width - len(v)) + v[len(prefix) :] for v in ids]
    )
    mask = torch.tensor(
        [
            [1] * len(prefix) + [0] * (width - len(v)) + [1] * (len(v) - len(prefix))
            for v in ids
        ]
    )
    check(
        [x[m.bool()].tolist() for x, m in zip(padded, mask, strict=True)] == ids,
        "Padding changed a question",
    )
    first = []

    def capture(layer, args, out):
        if first:
            return
        logits = out.logits[:, -1].float()
        check(
            logits.shape[0] == n and torch.isfinite(logits).all().item(),
            "Invalid first-token scores",
        )
        first.extend(
            zip(
                logits.argmax(-1).tolist(),
                logits[:, codes].tolist(),
                logits.logsumexp(-1).tolist(),
                strict=True,
            )
        )

    with torch.inference_mode():
        if prefix:
            cache = model(
                input_ids=torch.tensor([prefix]), use_cache=True, logits_to_keep=1
            ).cache
            cache.batch_repeat_interleave(n)
            opts["cache"] = cache
        hook = base.register_forward_hook(capture)
        try:
            seq = model.generate(
                input_ids=padded, attention_mask=mask, generation_config=cfg, **opts
            )
        finally:
            hook.remove()
    check(torch.equal(seq[:, :width], padded), "Prefix changed")
    result = []
    for row, (top, ls, z) in zip(seq[:, width:].tolist(), first, strict=True):
        check(row[0] == top, "Greedy token mismatch")
        end = next((i for i, t in enumerate(row) if t in stops), len(row))
        done = end < len(row)
        result.append(
            {
                "ids": row[: end + int(done)],
                "text": tok.decode(row[:end], skip_special_tokens=False),
                "finish": "stop" if done else "length",
                "first": c.CODES[codes.index(top)] if top in codes else "-",
                "logits": ls,
                "log_z": z,
            }
        )
    return result


def batch(loaded, questions):
    _, _, tok, muse, _ = loaded
    codes, ids = encode(tok, questions, muse)
    fp = fingerprint(ids, len(questions))
    for q, (n, h, w, j), reply in zip(
        questions, fp, generate(loaded, ids, codes), strict=True
    ):
        yield {
            "id": q["id"],
            "prompt_sha": digest(q["prompt"]),
            "tokens": n,
            "input": h,
            "width": w,
            "slot": j,
            **reply,
        }


def sha(f):
    with open(f, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify(key, folder):
    pins = json.loads(c.read("pins.json"))
    check(versions() == pins["versions"], "Runtime changed")
    for path, h in pins["source"].items():
        check(sha(c.HERE / path) == h, "Changed source " + path)
    ref = pins["models"][key]
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {f for f in ref["files"] if f.endswith(".safetensors")},
        "Unexpected weights",
    )
    for name, h in ref["files"].items():
        check(sha(folder / name) == h, "Changed " + name)
    return ref


def collect(key, folder, out):
    prepare(12)
    out.mkdir(exist_ok=True, parents=True)
    ref = verify(key, folder)
    loaded = load(folder)
    check(
        loaded[-1] == ref["stops"] and loaded[2].pad_token_id == ref["pad"],
        "Stop or padding changed",
    )
    print("Verified", key, flush=True)
    for name in ("bridge", "questions"):
        items = c.lines(name + ".jsonl")
        for i in range(0, len(items), c.BATCH):
            path = out / f"{name}-{i}.json"
            if path.exists():
                print("Already saved", path.name, flush=True)
                continue
            start = time.monotonic()
            group = items[i : i + c.BATCH]
            codes, ids = encode(loaded[2], group, loaded[3])
            check(
                codes == ref["codes"]
                and fingerprint(ids, c.BATCH) == ref[name][i : i + c.BATCH],
                "Input changed",
            )
            rows = list(batch(loaded, group))
            check(len(rows) == c.BATCH, "Incomplete collection")
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(c.compact(rows) + "\n")
            print(
                "Saved",
                path.name,
                len(rows),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=c.MODELS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.key, args.folder, args.out)
