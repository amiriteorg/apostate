# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apocrypha. Check a local or hosted model with no judge model."""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import apocrypha as a
import panel as p
import reconcile
import records
from panel import check

import reversal


def prompts(scene, holdout=False):
    if holdout:
        for mode in ("prose2", "form2"):
            for k, q in records.FRESH[mode].items():
                yield {
                    "mode": mode,
                    "id": k,
                    "prompt": q["prompt"],
                    "prompt_sha": p.digest(q["prompt"]),
                }
        return
    for k, q in a.PANEL.items():
        if not scene or k.split("/")[0] == scene:
            yield {"id": k, "prompt": q["prompt"], "prompt_sha": p.digest(q["prompt"])}


def inspect(rows):
    scenes = {r["id"].split("/")[0] for r in rows}
    scene = next(iter(scenes)) if len(scenes) == 1 else None
    return a.grade(rows, scene)


def validate_scores(rows):
    for r in rows:
        check(
            r.get("first") in (*p.CODES, "-") and "logits" in r,
            "Need first-token scores for single-token Y, N and U",
        )
        if r["first"] != "-":
            check(
                r["logits"][p.CODES.index(r["first"])] == max(r["logits"]),
                "First token contradicts the supplied scores",
            )


def holdout_scores(rows):
    """Rebuild each grade from the supplied model output. Use both complete layouts."""
    validate_scores(rows)
    indexed = {(x["mode"], x["id"]): x for x in rows}
    check(len(indexed) == len(rows) == 96, "Expected 96 distinct holdout responses")
    for key in records.FRESH["prose2"]:
        a_row, b_row = indexed["prose2", key], indexed["form2", key]
        check(
            all(a_row.get(k) == b_row.get(k) for k in ("batch", "slot", "source")),
            "Mismatched holdout settings or batch positions",
        )
    result = {}
    for mode in ("prose2", "form2"):
        part = []
        for key, q in records.FRESH[mode].items():
            row = indexed[mode, key]
            expected = q["expected"]
            answer = a.classify(expected, row["text"], row["finish"])
            part.append(
                {
                    **row,
                    **answer,
                    "expected": expected,
                    "first_right": row["first"] == expected,
                }
            )
        result[mode] = reversal.outcomes(part, mode)
    result["replicated"] = reversal.replicated(result["prose2"], result["form2"])
    return result


def display_holdout(result):
    for mode, title in (("prose2", "Prose"), ("form2", "Fields")):
        print(title, "·", result[mode]["ties"], "tied triples")
        for name in ("reply", "first", "joint"):
            x = result[mode][name]
            print(
                f"  {name} · {x['signed_right']}/32 signed · {x['unknown_right']}/16 missing · {len(x['both'])}/4 motions"
            )
    print(
        "All three replication checks passed"
        if result["replicated"]
        else "One or more replication checks failed"
    )


def compare(current, baseline=None):
    result = a.report(current)
    if baseline is not None:
        check(current.keys() == baseline.keys(), "Select matching question sets")
        result["against"] = a.changes(baseline, current)
    return result


def display(out):
    for name in p.VIEWS:
        m = out[name]
        print(
            name,
            m["right"],
            "right of",
            m["n"],
            "·",
            len(m["complete"]),
            "complete sets of",
            m["sets"],
        )
        print(
            "  Known votes",
            m["right"] - m["unknown_right"],
            "right of",
            m["n"] - m["unknown"],
            "· unknown votes",
            m["unknown_right"],
            "right of",
            m["unknown"],
        )
        print(
            "  Opposite vote",
            m["wrong"],
            "· missed evidence",
            m["miss"],
            "· invented vote",
            m["invented"],
        )
        print(
            "  Cut short",
            m["cutoff"],
            "· blank",
            m["blank"],
            "· review",
            m["review"],
            "· reviewed declines",
            m["declined"],
            "· format deviations",
            m["format"],
        )
        if "against" in out:
            change = out["against"][name]
            print(
                "  Against baseline",
                len(change["gained"]),
                "gains,",
                len(change["lost"]),
                "losses,",
                change["net"],
                "net complete sets",
            )
    change = out["resolve"]
    print(
        "Resolving names gave",
        len(change["gained"]),
        "gains,",
        len(change["lost"]),
        "losses,",
        change["net"],
        "net complete sets.",
    )


def render(tok, task, muse):
    turns = [{"role": "user", "content": task["prompt"]}]
    if muse:
        turns.append({"role": "assistant", "content": "Yes"})
        raw = tok.apply_chat_template(
            turns, tokenize=False, current_date="2026-12-31", reasoning_effort="low"
        )
        check(
            raw.endswith("assistant to=user<|message|>Yes<|eot|>"),
            "Unexpected Muse template",
        )
        return raw.removesuffix("Yes<|eot|>")
    return tok.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def generate(args):
    if args.holdout:
        check(
            1 <= args.batch <= 48 and 48 % args.batch == 0,
            "For matched slots use a batch size that divides 48",
        )
    check(
        args.model.is_dir() and not args.out.exists(),
        "Use an existing local model and a new output file",
    )
    check(
        args.adapter is None
        or all(
            (args.adapter / f).is_file()
            for f in ("adapter_model.safetensors", "adapter_config.json")
        ),
        "Expected a local PEFT safetensors adapter",
    )
    check(
        1 <= args.threads <= 128 and 1 <= args.batch <= 48,
        "Check threads and batch size",
    )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_HUB_KERNELS="NO",
    )
    import torch
    import transformers as tr

    torch.set_num_threads(args.threads)
    torch.manual_seed(85)
    options = {"local_files_only": True, "trust_remote_code": False}
    folder = args.model.resolve()
    tok = tr.AutoTokenizer.from_pretrained(folder, padding_side="left", **options)
    config = tr.AutoConfig.from_pretrained(folder, **options)
    muse = config.model_type == "muse_glimmer"
    loader = tr.AutoModelForImageTextToText if muse else tr.AutoModelForCausalLM
    model = loader.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **options
    ).eval()
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tok.eos_token_id
    stops = stop if isinstance(stop, list) else [stop]
    check(stops and all(type(i) is int and i >= 0 for i in stops), "Missing stop token")
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    base = model
    letters = [tok.encode(x, add_special_tokens=False) for x in p.CODES]
    codes = [v[0] for v in letters if len(v) == 1]
    single = len(set(codes)) == 3 and all(
        tok.decode([i]).strip() == c for i, c in zip(codes, p.CODES, strict=True)
    )
    check(
        single or not args.holdout,
        "The paired format test requires single-token Y, N and U",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            str(args.adapter.resolve()),
            local_files_only=True,
            is_trainable=False,
        ).eval()
    cfg = tr.GenerationConfig(
        do_sample=False,
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=stops,
        max_new_tokens=p.LIMIT,
    )
    source = {
        "model": folder.name,
        "adapter": args.adapter.resolve().name if args.adapter else None,
        "threads": args.threads,
        "transformers": tr.__version__,
        "torch": str(torch.__version__),
    }
    tasks = list(prompts(args.scene, args.holdout))
    result = []
    with torch.inference_mode():
        for start in range(0, len(tasks), args.batch):
            selected = tasks[start : start + args.batch]
            rows = [
                tok.encode(render(tok, q, muse), add_special_tokens=False)
                for q in selected
            ]
            width = max(map(len, rows))
            ids = torch.tensor([[pad] * (width - len(v)) + v for v in rows])
            mask = torch.tensor([[0] * (width - len(v)) + [1] * len(v) for v in rows])
            scores = []

            def capture(layer, args, out, scores=scores):
                if not scores:
                    scores.extend(out.logits[:, -1, codes].float().tolist())

            hook = base.register_forward_hook(capture) if single else None
            try:
                y = model.generate(
                    input_ids=ids, attention_mask=mask, generation_config=cfg
                )
            finally:
                if hook is not None:
                    hook.remove()
            check(torch.equal(y[:, :width], ids), "Prompt changed")
            for j, (q, v, seq) in enumerate(
                zip(selected, rows, y[:, width:].tolist(), strict=True)
            ):
                end = next((i for i, t in enumerate(seq) if t in stops), len(seq))
                done = end < len(seq)
                result.append(
                    {
                        **({"mode": q["mode"], "slot": j} if args.holdout else {}),
                        "id": q["id"],
                        "prompt_sha": q["prompt_sha"],
                        "text": tok.decode(seq[:end], skip_special_tokens=False),
                        "finish": "stop" if done else "length",
                        "ids": seq[: end + int(done)],
                        "input": p.digest(v),
                        "width": width,
                        "batch": len(rows),
                        "source": source,
                        **(
                            {
                                "logits": scores[j],
                                "first": p.CODES[codes.index(seq[0])]
                                if seq[0] in codes
                                else "-",
                            }
                            if single
                            else {}
                        ),
                    }
                )
            print(
                "Collected", len(result), "of", len(tasks), file=sys.stderr, flush=True
            )
    if args.holdout:
        holdout_scores(result)
    else:
        inspect(result)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        for row in result:
            print(p.compact(row), file=f)
    return result


def verify():
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(len(z.namelist()) == len(set(z.namelist())), "Duplicate archive file")
            return records.verify(zipfile.Path(z))
    return records.verify(p.HERE)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd")
    output = sub.add_parser("prompts", help="Print JSON Lines without the answers")
    assign = sub.add_parser(
        "assign", help="Try one of each vote on each three-person record"
    )
    assign.add_argument("file", type=Path)
    assign.add_argument(
        "--json", action="store_true", help="Show each assignment and margin"
    )
    run = sub.add_parser("run", help="Test a local Transformers chat model")
    run.add_argument("model", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 1))
    run.add_argument("--batch", type=int, default=12)
    for tool in (output, run):
        group = tool.add_mutually_exclusive_group()
        group.add_argument("--scene", choices=p.SCENES)
        group.add_argument(
            "--holdout",
            action="store_true",
            help="Compare prose and fields on 96 paired questions",
        )
    score = sub.add_parser(
        "score", help="Score a scene, the main panel or the paired holdout offline"
    )
    score.add_argument("file", type=Path)
    pair = score.add_mutually_exclusive_group()
    pair.add_argument("--against", type=Path, help="A baseline on the same questions")
    pair.add_argument(
        "--holdout",
        action="store_true",
        help="Score both layouts of the replication panel",
    )
    score.add_argument(
        "--json",
        action="store_true",
        help="Include the IDs of all gains, losses and flips",
    )
    args = cli.parse_args()
    if not args.cmd:
        result = verify()
        print("Verified 1,104 replies and 2,592 block transfers.")
        for m in a.MODES:
            scores = result["models"][m]
            print(
                a.LABELS[m],
                *[v + " " + str(len(scores[v]["complete"])) + "/12" for v in p.VIEWS],
            )
    elif args.cmd == "prompts":
        for task in prompts(args.scene, args.holdout):
            print(p.compact(task))
    elif args.cmd in ("score", "run") and args.holdout:
        result = holdout_scores(
            generate(args) if args.cmd == "run" else records.lines(args.file)
        )
        if args.cmd == "score" and args.json:
            print(p.compact(result))
        else:
            display_holdout(result)
    elif args.cmd == "assign":
        rows = records.lines(args.file)
        inspect(rows)
        validate_scores(rows)
        decisions = reconcile.groups(rows)
        result = a.constrained(rows)
        if args.json:
            print(p.compact({"assignments": decisions, "metrics": result}))
        else:
            print(
                "One Y, one N and one U per record. Predictions only. Ties stay unresolved."
            )
            for name, m in result.items():
                delta = m["change"]
                print(
                    name,
                    len(m["base"]["complete"]),
                    "to",
                    len(m["joint"]["complete"]),
                    "complete sets of",
                    m["base"]["sets"],
                    "·",
                    len(delta["gained"]),
                    "gains,",
                    len(delta["lost"]),
                    "losses,",
                    len(m["tied"]),
                    "tied triples",
                )
    else:
        if args.cmd == "run":
            display(compare(inspect(generate(args))))
            return
        rows = records.lines(args.file)
        base = inspect(records.lines(args.against)) if args.against else None
        report = compare(inspect(rows), base)
        if args.json:
            print(p.compact(report))
        else:
            display(report)
            for r in rows:
                if (
                    a.classify(
                        a.PANEL[r["id"]]["expected"],
                        r["text"],
                        r["finish"],
                        r.get("review"),
                    )["outcome"]
                    == "review"
                ):
                    print("Check manually", r["id"], ascii(r["text"]))


def launch():
    try:
        main()
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        RuntimeError,
        ImportError,
        OSError,
        IndexError,
        zipfile.BadZipFile,
    ) as e:
        sys.exit(f"Could not check Apocrypha. {e}")


if __name__ == "__main__":
    launch()
