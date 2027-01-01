# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the same eight decisions at two widths before and after a local change."""

import argparse
import gc
import os
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

import synod as s
from synod import require


@contextmanager
def data():
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            yield zipfile.Path(z)
    else:
        yield s.HERE


def report(obj, questions):
    """Check all four cells of the comparison before reporting any gain."""
    require(
        obj["version"] == 1 and obj["kind"] in ("repeat", "adapter", "checkpoint"),
        "Unsupported run",
    )
    group = obj["group"]
    require(group in s.GROUPS, "Unknown question group")
    qs = [q for q in questions if s.group(q["id"]) == group]
    require(len(qs) == 8, "Expected eight questions")
    cfg = obj["settings"]
    require(
        all(isinstance(obj[k], str) and obj[k].strip() for k in ("before", "after")),
        "Missing model name",
    )
    require(
        type(cfg["width"]) is int
        and cfg["width"] > 0
        and cfg["extra"] == 17
        and cfg["limit"] == 12
        and cfg["batch"] == 8,
        "Check run settings",
    )
    stops = cfg["stops"]
    require(
        isinstance(stops, list)
        and stops
        and all(type(i) is int and i >= 0 for i in stops),
        "Check stops",
    )
    require(
        type(cfg["pad"]) is int and cfg["pad"] >= 0 and s.SHA.fullmatch(cfg["vocab"]),
        "Check vocabulary",
    )
    arms = {}
    for side in ("before", "after"):
        cells = arms[side] = {}
        run = obj["runs"][side]
        require(run["settings"] == cfg, "Different inputs or runtime")
        require(set(run["replies"]) == set(s.MAIN), "Need both widths")
        for t in s.MAIN:
            rows = run["replies"][t]
            require(len(rows) == 8, "Missing answers")
            group_rows = cells[t] = {}
            for slot, (q, r) in enumerate(zip(qs, rows, strict=True)):
                k = q["id"]
                length, sha = cfg["inputs"][k]
                require(
                    type(length) is int
                    and 0 < length <= cfg["width"]
                    and s.SHA.fullmatch(sha),
                    "Check prompt",
                )
                require(
                    (r["id"], r["slot"], r["input"]) == (k, slot, sha),
                    "Prompt or slot mismatch",
                )
                require(
                    r["width"] == cfg["width"] + (17 if t == "wide" else 0),
                    "Width mismatch",
                )
                s.validate_ids(r, stops, 12)
                group_rows[k] = {**r, **s.judge(q, r["text"], r["finish"])}
    a, b = arms.values()
    return {
        "stable": s.stable(a, [b]),
        "changes": {t: s.contrast(a[t], b[t]) for t in s.MAIN},
        "padding": {arm: s.contrast(g["batch"], g["wide"]) for arm, g in arms.items()},
        "rates": {arm: {t: s.rates(g[t]) for t in s.MAIN} for arm, g in arms.items()},
    }


def inputs(tok, questions, muse):
    all_ids = []
    for q in questions:
        history = [{"role": "user", "content": q["prompt"]}]
        if muse:
            history.append({"role": "assistant", "content": "Yes"})
            raw = tok.apply_chat_template(
                history,
                tokenize=False,
                current_date="2026-12-31",
                reasoning_effort="low",
            )
            require(
                raw.endswith("assistant to=user<|message|>Yes<|eot|>"),
                "Check Muse prompt",
            )
            raw = raw.removesuffix("Yes<|eot|>")
        else:
            raw = tok.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        ids = tok.encode(raw, add_special_tokens=False)
        require(ids, "Empty prompt")
        all_ids.append(ids)
    return all_ids


def measure(model, qs, tok, rows, cfg):
    import torch
    from transformers import GenerationConfig

    by_width = {}
    options = GenerationConfig(
        do_sample=False,
        use_cache=True,
        pad_token_id=cfg["pad"],
        eos_token_id=cfg["stops"],
        max_new_tokens=12,
    )
    with torch.inference_mode():
        for label in s.MAIN:
            width = cfg["width"] + (17 if label == "wide" else 0)
            x = torch.tensor([[cfg["pad"]] * (width - len(v)) + v for v in rows])
            mask = torch.tensor([[0] * (width - len(v)) + [1] * len(v) for v in rows])
            require(
                [v[m.bool()].tolist() for v, m in zip(x, mask, strict=True)] == rows,
                "Changed visible IDs",
            )
            output = model.generate(
                input_ids=x, attention_mask=mask, generation_config=options
            )
            require(torch.equal(x, output[:, :width]), "Changed input")
            replies = []
            for j, (q, seq) in enumerate(
                zip(qs, output[:, width:].tolist(), strict=True)
            ):
                pos = next(
                    (k for k, t in enumerate(seq) if t in cfg["stops"]), len(seq)
                )
                done = pos != len(seq)
                replies.append(
                    {
                        "id": q["id"],
                        "slot": j,
                        "input": cfg["inputs"][q["id"]][1],
                        "width": width,
                        "text": tok.decode(seq[:pos], skip_special_tokens=False),
                        "finish": "stop" if done else "length",
                        "ids": seq[: pos + int(done)],
                    }
                )
            by_width[label] = replies
            print(
                "Collected",
                len(replies),
                "at",
                width,
                "positions",
                file=sys.stderr,
                flush=True,
            )
    return {"settings": cfg, "replies": by_width}


def load(folder, qs, expected=None):
    import torch
    import transformers as tr

    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = tr.AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    config = tr.AutoConfig.from_pretrained(folder, **kw)
    muse = config.model_type == "muse_glimmer"
    rows = inputs(tokenizer, qs, muse)
    loader = tr.AutoModelForImageTextToText if muse else tr.AutoModelForCausalLM
    model = loader.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tokenizer.eos_token_id
    stops = stop if isinstance(stop, list) else [stop]
    require(stops and all(type(i) is int for i in stops), "No stop token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stops[0]
    cfg = {
        "inputs": {
            q["id"]: [len(v), s.sha(s.compact(v).encode())]
            for q, v in zip(qs, rows, strict=True)
        },
        "stops": stops,
        "pad": pad,
        "width": max(map(len, rows)),
        "extra": 17,
        "limit": 12,
        "batch": 8,
        "vocab": s.sha(s.compact(sorted(tokenizer.get_vocab().items())).encode()),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "transformers": tr.__version__,
        "architecture": config.model_type,
        "attention": getattr(
            model.config.get_text_config(), "_attn_implementation", None
        ),
    }
    require(
        expected is None or expected == cfg,
        "Different tokenization, model family or settings",
    )
    return model, tokenizer, rows, cfg


def collect(args, questions):
    other = args.adapter or args.other or args.weights
    require(args.weights.is_dir() and other.is_dir(), "Use local model directories")
    require(not args.output.exists(), "Use a new output file")
    require(1 <= args.threads <= 128, "Check thread count")
    if args.adapter:
        require(
            all(
                (args.adapter / f).is_file()
                for f in ("adapter_model.safetensors", "adapter_config.json")
            ),
            "Use a local safetensors adapter",
        )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
    )
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(97)
    qs = [q for q in questions if s.group(q["id"]) == args.group]
    model, tok, rows, cfg = load(args.weights, qs)
    before = measure(model, qs, tok, rows, cfg)
    obj = {
        "version": 1,
        "group": args.group,
        "before": args.weights.resolve().name,
        "after": other.resolve().name,
        "settings": cfg,
        "kind": "repeat",
    }
    if args.adapter:
        import peft

        obj.update(kind="adapter", peft=peft.__version__)
        model = peft.PeftModel.from_pretrained(
            model,
            str(other.resolve()),
            local_files_only=True,
            autocast_adapter_dtype=True,
            is_trainable=False,
        ).eval()
    elif args.other:
        del model
        gc.collect()
        model, tok, rows, cfg = load(other, qs, cfg)
        obj["kind"] = "checkpoint"
    obj["runs"] = {"before": before, "after": measure(model, qs, tok, rows, cfg)}
    return obj


def compare(left, right, questions):
    """Compare two edits only after reproducing the unedited run at both widths."""
    for obj in (left, right):
        report(obj, questions)
    require(
        left["group"] == right["group"]
        and left["settings"] == right["settings"]
        and left["before"] == right["before"],
        "Different base model label, inputs or runtime",
    )
    require(
        left["runs"]["before"] == right["runs"]["before"],
        "The original replies differ. Check the baseline before comparing edits.",
    )
    return {
        **left,
        "before": left["after"],
        "after": right["after"],
        "runs": {"before": left["runs"]["after"], "after": right["runs"]["after"]},
    }


def show(obj, r):
    print(obj["before"], "→", obj["after"], "·", obj["group"])
    for arm in ("before", "after"):
        for t in s.MAIN:
            m = r["rates"][arm][t]
            print(
                arm,
                t,
                m["right"],
                "right of 8,",
                m["exact"],
                "exact,",
                m["pairs"],
                "complete pairs of 4",
            )
        print(arm, "reversals with padding", len(r["padding"][arm]["reversed"]))
    for tag in s.MAIN:
        keys = r["changes"][tag]["ids"]
        print(tag, "different token sequences", len(keys), "of 8", *keys)
    for label, keys in r["stable"].items():
        print(label, len(keys), *keys)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd")
    run = sub.add_parser("run", help="Compare two local runs on eight questions")
    run.add_argument("weights", type=Path)
    run.add_argument("output", type=Path)
    choice = run.add_mutually_exclusive_group(required=True)
    choice.add_argument("--adapter", type=Path, help="Local PEFT adapter directory")
    choice.add_argument("--other", type=Path, help="Local edited checkpoint directory")
    choice.add_argument(
        "--repeat", action="store_true", help="Run the same model again"
    )
    run.add_argument("--group", choices=s.GROUPS, default="sermon-en")
    run.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 1))
    score = sub.add_parser(
        "score", help="Check a local comparison without loading a model"
    )
    score.add_argument("file", type=Path)
    pair = sub.add_parser("compare", help="Compare edits with identical baseline runs")
    pair.add_argument("first", type=Path)
    pair.add_argument("second", type=Path)
    args = cli.parse_args()
    with data() as root:
        if not args.cmd:
            x = s.verify(root)
            print("Synod verified 648 replies to 48 questions.")
            for tag in s.MAIN:
                print(
                    tag,
                    "live vs merged,",
                    len(x["merge"][tag]["ids"]),
                    "different token sequences of 48",
                )
            for name, r in x["edits"].items():
                print(
                    name,
                    len(r["fixed"]),
                    "consistent fixes,",
                    len(r["broken"]),
                    "consistent losses,",
                    "prefer edit" if r["prefer"] else "keep stock",
                )
            return
        qs = s.read(root / "questions.json")
        if args.cmd == "compare":
            obj = compare(s.read(args.first), s.read(args.second), qs)
            print("All 16 original replies matched. Comparing the two candidates.")
        else:
            obj = collect(args, qs) if args.cmd == "run" else s.read(args.file)
        result = report(obj, qs)
        if args.cmd == "run":
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                print(s.compact(obj), file=f)
        show(obj, result)


def launch():
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        AttributeError,
        RuntimeError,
        ImportError,
        IndexError,
    ) as e:
        sys.exit(f"Synod could not complete the check. {e}")


if __name__ == "__main__":
    launch()
