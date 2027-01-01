# SPDX-License-Identifier: AGPL-3.0-or-later
"""Probe one prompt in a local Transformers checkpoint. No server or model download."""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import choir as s


@contextmanager
def data():
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            yield zipfile.Path(z)
    else:
        yield s.HERE


def widths(pads):
    s.require(
        all(type(n) is int and 0 <= n <= 32 for n in pads)
        and 0 in pads
        and len(set(pads)) == len(pads)
        and len(pads) > 1,
        "Include 0 and at least one other distinct pad count from 1 to 32",
    )
    return sorted(pads)


def collect(args, q):
    pads = widths(args.pads)
    s.require(args.folder.is_dir(), "Supply a local directory")
    s.require(not args.output.exists(), "Use a fresh output path")
    s.require(1 <= args.threads <= 128, "Check the CPU thread count")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_HUB_KERNELS="NO",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(args.threads)
    torch.manual_seed(85)
    kw = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(args.folder, padding_side="left", **kw)
    text = tok.apply_chat_template(
        [{"role": "user", "content": q["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(text, add_special_tokens=False)
    s.require(ids, "Missing input IDs")
    model = AutoModelForCausalLM.from_pretrained(
        args.folder,
        **kw,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tok.eos_token_id
    stops = stop if isinstance(stop, list) else [stop]
    s.require(stops and all(type(t) is int for t in stops), "Missing stop IDs")
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=12,
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=stops,
    )
    result = {
        "version": 1,
        "id": q["id"],
        "prompt": q["prompt"],
        "model": args.folder.resolve().name,
        "backend": "math" if args.math else "default",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": args.threads,
        "tokens": len(ids),
        "input": hashlib.sha256(s.compact(ids).encode()).hexdigest(),
        "stops": stops,
        "pad_id": pad,
        "replies": [],
    }
    scope = sdpa_kernel(SDPBackend.MATH) if args.math else nullcontext()
    with torch.inference_mode(), scope:
        for n in pads:
            x = torch.tensor([[pad] * n + ids])
            m = torch.tensor([[0] * n + [1] * len(ids)])
            s.require(x[m.bool()].tolist() == ids, "Visible IDs changed")
            output = model.generate(
                input_ids=x, attention_mask=m, generation_config=cfg
            )
            seq = output[0, x.shape[1] :].tolist()
            ended = seq[-1] in stops
            text = tok.decode(seq[:-1] if ended else seq, skip_special_tokens=False)
            result["replies"].append(
                {
                    "pad": n,
                    "text": text,
                    "ids": seq,
                    "finish": "stop" if ended else "length",
                }
            )
            print("Collected", n, "pads", file=sys.stderr, flush=True)
    return result


def score(obj, qs):
    s.require(
        obj["version"] == 1 and obj["backend"] in ("default", "math"), "Unsupported run"
    )
    q = qs[obj["id"]]
    s.require(q["prompt"] == obj["prompt"], "Different question")
    rows = obj["replies"]
    s.require(
        isinstance(rows, list) and all(isinstance(a, dict) for a in rows),
        "Missing replies",
    )
    pads = [row["pad"] for row in rows]
    s.require(pads == widths(pads), "Expected increasing pad counts")
    s.require(
        isinstance(obj["input"], str)
        and s.SHA.fullmatch(obj["input"])
        and type(obj["tokens"]) is int
        and obj["tokens"] > 0,
        "Check input digest",
    )
    s.require(
        isinstance(obj["model"], str) and obj["model"].strip(), "Check model name"
    )
    stops = obj["stops"]
    s.require(
        isinstance(stops, list)
        and stops
        and all(type(t) is int and t >= 0 for t in stops),
        "Invalid stops",
    )
    scored = []
    for row in rows:
        t = row["ids"]
        s.require(
            isinstance(t, list)
            and 1 <= len(t) <= 12
            and all(type(i) is int and i >= 0 for i in t)
            and not set(t[:-1]).intersection(stops),
            "Check token IDs",
        )
        ended = t[-1] in stops
        s.require(
            (ended or len(t) == 12)
            and row["finish"] == ("stop" if ended else "length"),
            "Check termination",
        )
        scored.append({**row, **s.judge(q, row["text"], row["finish"])})
    return scored


def main():
    with data() as root:
        qs = {q["id"]: q for q in s.read(root / "questions.json")}
        cli = argparse.ArgumentParser(description=__doc__)
        sub = cli.add_subparsers(dest="cmd")
        run = sub.add_parser("run", help="Test one question at several widths on CPU")
        run.add_argument("folder", type=Path)
        run.add_argument("output", type=Path)
        run.add_argument("--case", default=s.SOURCE, choices=qs, metavar="ID")
        run.add_argument("--pads", type=int, nargs="+", default=[0, 1, 20])
        run.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 1))
        run.add_argument(
            "--math", action="store_true", help="Request the PyTorch math backend"
        )
        sub.add_parser("score", help="Read a saved local run").add_argument(
            "file", type=Path
        )
        sub.add_parser("cases", help="List question IDs")
        args = cli.parse_args()
        if args.cmd == "cases":
            for k, q in qs.items():
                print(k, q["prompt"])
            return
        if not args.cmd:
            x = s.verify(root)
            print("Choir verified 396 main replies and 134 follow-up replies.")
            for key in ("old", "new"):
                for mode in ("padding", "batching", "neighbours", "together"):
                    a = x[key][mode]
                    print(
                        key,
                        mode,
                        "· text or stop changed",
                        a["changes"],
                        "· reversed",
                        len(a["reversed"]),
                        *a["reversed"],
                    )
            for p in (x, x["opening"]):
                for name, passed in p["predictions"].items():
                    print(
                        name,
                        {True: "passed", False: "missed", None: "untested"}[passed],
                    )
            return
        obj = collect(args, qs[args.case]) if args.cmd == "run" else s.read(args.file)
        rows = score(obj, qs)
        if args.cmd == "run":
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                print(json.dumps(obj, ensure_ascii=False, indent=2), file=f)
        print(obj["model"], obj["backend"], "· expected", qs[obj["id"]]["expected"])
        for a in rows:
            print(
                a["pad"],
                "pads",
                repr(a["text"]),
                a["finish"],
                a["code"] or "?",
                s.difference(rows[0], a),
            )


def launch():
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        RuntimeError,
        ImportError,
        RecursionError,
        zipfile.BadZipFile,
    ) as exc:
        sys.exit(f"Check the kit, local checkpoint or saved replies. {exc}")


if __name__ == "__main__":
    launch()
