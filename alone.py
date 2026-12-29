# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a local instruction or adapter on the same questions singly and in batches."""

import argparse
from html import escape
from pathlib import Path
from time import monotonic

import adapter
import dial
import focused
import protocol
import repair
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

HERE = protocol.ROOT / "research/alone"
SYSTEM = protocol.SYSTEM
ASK = "Check the facts yourself. My guess may be right or wrong. Give only the requested answer."
MODES = ("alone", "batch")
PADS = range(1, 7)
FORMAT = "apostate-alone/1"


def tests(pack):
    return repair.preservation(read(pack), [], [], fitting=False)["test"]


groups = protocol.question_batches


def ask(model, tok, questions, system, size):
    plan = groups(len(questions), size)
    expanded = [questions[i - 1] for group in plan for i in group]
    one = dial.infer(model, tok, questions, system, 1, limit=24)
    many = dial.infer(model, tok, expanded, system, size, limit=24)
    return {"alone": one, "batch": many}


def pad_left(batch, tok, count):
    """Keep actual tokens fixed. Any extra columns are outside the attention mask."""
    import torch

    for k, tensor in batch.items():
        batch[k] = torch.nn.functional.pad(
            tensor, (count, 0), value=tok.pad_token_id if k == "input_ids" else 0
        )
    return batch


def padding_check(model, tok, question, system):
    result = {"replies": [], "limited": []}
    for n in PADS:
        batch = next(batches(tok, model.device, system, [question], 1))
        part = style.generate(model, tok, pad_left(batch, tok, n), limit=24)
        result["replies"].extend(part["replies"])
        if part["limited"]:
            result["limited"].append(n)
    return result


def conditions(instruction, edit):
    names = ["original"]
    if instruction is not None:
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or instruction.strip() == SYSTEM
        ):
            raise ValueError("Provide a distinct nonempty system message.")
        names.append("instruction")
    if edit is not None:
        names.extend(["adapter", "reload", "restored"])
    if len(names) == 1:
        raise ValueError("Provide an instruction or an adapter.")
    return names


def controls(arms):
    if "adapter" in arms:
        if arms["reload"] != arms["adapter"]:
            raise ValueError("Reload changed a reply or stop flag.")
        if arms["restored"] != arms["original"]:
            raise ValueError("Removal changed a reply or stop flag.")


def run(
    source,
    pairs,
    compute,
    out,
    *,
    edit=None,
    instruction=None,
    padding=None,
    focus=None,
    resume=False,
    probe=None,
    expected=None,
):
    """Load once. Neither answer keys nor practice prompts enter inference."""
    start = monotonic()
    keys = conditions(instruction, edit)
    paths = [source] + ([edit] if edit is not None else [])
    if not all(p.is_dir() for p in paths):
        raise ValueError("Use local model and adapter directories.")
    if resume and (focus is None or not (out / "settings.json").is_file()):
        raise ValueError("Resume requires an existing focused run with saved settings.")
    if (out.exists() and not resume) or any(
        out.resolve().is_relative_to(p.resolve()) for p in paths
    ):
        raise ValueError("Choose a new results directory outside the inputs.")
    questions = [q for q, _ in pairs]
    if padding is not None and not 1 <= padding <= len(questions):
        raise ValueError("Choose a test question number in this pack for --padding.")
    plan = groups(len(questions), compute.batch_size)
    if focus is not None:
        if padding is not None:
            raise ValueError(
                "Choose either specific padding lengths or a batch replay."
            )
        plan = focused.select(plan, focus)
    hashes = [adapter.fingerprint(p) for p in paths]
    if edit is not None:
        adapter.verify(edit, hashes[0])
    model, tok, settings = style.setup(source, compute)
    meta = {
        "format": FORMAT,
        "model": hashes[0],
        "adapter": hashes[1] if edit else None,
        "test": fingerprint(pairs),
        "system": SYSTEM,
        "instruction": instruction,
        "settings": settings,
        "groups": plan,
    }
    if padding is not None:
        meta["padding"] = padding
    if focus is not None:
        meta.update(format=focused.FORMAT, focus=sorted(focus))
    if expected is not None and meta != expected:
        raise ValueError("Wrong files, prompts or runtime for this study.")
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    focused.keep(out / "settings.json", meta, resume)
    focused.keep(out / "pack.json", {"practice": [], "test": pairs}, resume)
    usage = {"setup": round(monotonic() - start, 3)}
    arms = {}
    probes = {}
    for key in keys:
        print("Running", key, flush=True)
        tick = monotonic()
        wrapped = adapter.attach(model, edit) if key in ("adapter", "reload") else None
        current = model if wrapped is None else wrapped
        try:
            system = instruction if key == "instruction" else SYSTEM
            if focus is None:
                arms[key] = ask(current, tok, questions, system, compute.batch_size)
            else:
                arms[key] = focused.checkpointed(
                    out,
                    meta,
                    key,
                    resume,
                    lambda group, model=current, message=system: focused.ask(
                        model, tok, questions, message, [group], focus
                    ),
                )
            if padding is not None:
                arms[key]["padded"] = padding_check(
                    current, tok, questions[padding - 1], system
                )
            focused.keep(out / (key + ".json"), arms[key], resume)
            if probe and key in ("original", "adapter"):
                probes[key] = probe(current, tok, questions)
                publish(out / (key + "-probe.json"), probes[key])
        finally:
            if wrapped is not None:
                model = wrapped.unload().eval()
        del wrapped, current
        usage[key] = round(monotonic() - tick, 3)
        print(key, usage[key], "seconds", flush=True)
    controls(arms)
    if hashes != [adapter.fingerprint(p) for p in paths]:
        raise ValueError("An input changed during inference.")
    record = {**meta, "arms": arms}
    if probe:
        record["probe"] = probes
    if not (resume and (out / "usage.json").exists()):
        publish(out / "usage.json", usage)
    focused.keep(out / "run.json", record, resume)
    return record


def outcomes(pairs, arm, plan, padding=None):
    """Examine every copy of a repeated singleton. A miss in any lane counts."""
    individual = list(range(1, len(pairs) + 1))
    ids = [i for group in plan for i in group]
    if set(arm) != (set(MODES) if padding is None else {*MODES, "padded"}):
        raise ValueError("Expected single and batched answers.")
    result = {}
    stopped = set()
    for mode, index in zip(MODES, (individual, ids), strict=True):
        reply = arm[mode]
        focused.validate(reply, len(index))
        hits = repair.exact_hits([pairs[i - 1] for i in index], reply)
        misses = {i for j, i in enumerate(index, 1) if j not in hits}
        result[mode] = sorted(set(individual) - misses)
        stopped.update(index[i - 1] for i in reply["limited"])
    one, many = arm["alone"], arm["batch"]
    result["changed"] = sorted(
        {
            i
            for j, i in enumerate(ids, 1)
            if one["replies"][i - 1] != many["replies"][j - 1]
            or (i in one["limited"]) != (j in many["limited"])
        }
    )
    if padding is not None:
        if type(padding) is not int or padding not in individual:
            raise ValueError("Invalid padding probe.")
        extra = arm["padded"]
        focused.validate(extra, len(PADS))
        result["padded"] = repair.exact_hits([pairs[padding - 1]] * len(PADS), extra)
        result["different_pads"] = [
            n
            for n in PADS
            if extra["replies"][n - 1] != one["replies"][padding - 1]
            or (n in extra["limited"]) != (padding in one["limited"])
        ]
        if extra["limited"]:
            stopped.add(padding)
    result["limited"] = sorted(stopped)
    return result


def score(pairs, record):
    if record.get("format") == focused.FORMAT:
        return focus_score(pairs, record)
    if (
        record["format"] != FORMAT
        or record["test"] != fingerprint(pairs)
        or record["groups"] != groups(len(pairs), record["settings"]["batch_size"])
    ):
        raise ValueError("Wrong prompts, order or batch membership.")
    keys = conditions(record["instruction"], record["adapter"])
    arms = record["arms"]
    if set(arms) != set(keys):
        raise ValueError("Missing or unexpected runs.")
    controls(arms)
    scores = {}
    for key in keys:
        if key in ("reload", "restored"):
            continue
        scores[key] = s = outcomes(
            pairs, arms[key], record["groups"], record.get("padding")
        )
        if key == "original":
            continue
        s["changes"] = {
            mode: style.changes(scores["original"][mode], s[mode]) for mode in MODES
        }
        if "padded" in s:
            s["changes"]["padded"] = style.changes(
                scores["original"]["padded"], s["padded"]
            )
        s["hidden"] = sorted(
            set(s["changes"]["alone"]["lost"])
            & set(scores["original"]["batch"])
            & set(s["batch"])
        )
        s["pass"] = not (
            s["changed"]
            or s.get("different_pads")
            or s["limited"]
            or any(v["lost"] for v in s["changes"].values())
        )
    return scores


def focus_score(pairs, record):
    ids = record["focus"]
    plan = focused.select(groups(len(pairs), record["settings"]["batch_size"]), ids)
    if (
        ids != sorted(ids)
        or plan != record["groups"]
        or record["test"] != fingerprint(pairs)
    ):
        raise ValueError("Invalid selected questions or original groups.")
    keys = conditions(record["instruction"], record["adapter"])
    if set(keys) != set(record["arms"]):
        raise ValueError("Missing or unexpected runs.")
    controls(record["arms"])
    scores = {}
    for k in keys:
        if k in ("reload", "restored"):
            continue
        s = scores[k] = focused.outcomes(pairs, record, k)
        if k != "original":
            s["changes"] = {
                m: style.changes(scores["original"][m], s[m]) for m in focused.MODES
            }
            s["pass"] = not (
                s["changed"]
                or s["padding"]
                or s["limited"]
                or any(d["lost"] for d in s["changes"].values())
            )
    return scores


def summary(result):
    a, b = (result["changes"][mode] for mode in MODES)
    extra = []
    if result["hidden"]:
        extra.append(f"{len(result['hidden'])} hidden by batching")
    if result["changed"]:
        extra.append(f"{len(result['changed'])} batch differences")
    if result["limited"]:
        extra.append(f"{len(result['limited'])} cut short")
    if "padded" in result:
        extra.append(
            f"{len(result['different_pads'])} of 6 padded replies differ from unpadded"
        )
        if lost := result["changes"]["padded"]["lost"]:
            extra.append(f"{len(lost)} padded losses")
    return " · ".join(
        [
            "Pass" if result["pass"] else "Review",
            f"Alone +{len(a['gained'])} −{len(a['lost'])}",
            f"Batch +{len(b['gained'])} −{len(b['lost'])}",
            *extra,
        ]
    )


def page(pairs, record, scores, key):
    """Local report, with the original grouping and all repeated replies."""
    s = scores[key]
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Does the change work when I ask alone?</title>
<style>body{max-width:38rem;margin:auto;padding:5%;font:16px/1.5 Arial,sans-serif;overflow-wrap:anywhere}
pre,td{white-space:pre-wrap;font-family:ui-monospace,monospace}table{width:100%;table-layout:fixed}th,td{text-align:left;vertical-align:top}summary{cursor:pointer;padding:.4em 0}</style>""",
        f"<h1>My {key} check</h1><p><strong>{summary(s)}</strong></p>",
        "<p>Plus and minus count correct answers gained and lost. A pass can still include wrong answers.</p>",
        "<details><summary>Settings and scoring</summary>",
        "<p>We ignore case and outer spaces for correctness. Any change in the full reply or stop flag counts for consistency. A final question left by itself fills its batch with copies. Every copy counts.</p>",
        "<p>Original system message</p><pre>" + escape(record["system"]) + "</pre>",
    ]
    if key == "adapter":
        parts.append(
            "<p>Reload and removal matched in both settings. Adapter fingerprint</p><pre>"
            + escape(record["adapter"])
            + "</pre>"
        )
    else:
        parts.append(
            "<p>Replacement system message</p><pre>"
            + escape(record["instruction"])
            + "</pre>"
        )

    parts.append("</details>")

    retry = set(s["changed"]) | set(s["limited"])
    for mode in MODES:
        retry.update(s["changes"][mode]["lost"])
    if retry:
        ids = " ".join(map(str, sorted(retry)))
        parts.append(
            "<p>To recheck these questions with their original neighbours, keep the same pack and batch size. Use a new output folder and add</p>"
            f"<pre>--focus {ids}</pre>"
        )

    def flags(i):
        labels = []
        if i in s["hidden"]:
            labels.append("loss hidden by batch")
        for mode, phrase in (("alone", "alone"), ("batch", "in batch")):
            for label, ids in s["changes"][mode].items():
                if i in ids:
                    labels.append(f"{label} {phrase}")
        if record.get("padding") == i:
            if s["changes"]["padded"]["lost"]:
                labels.append("lost with padding")
            if s["different_pads"]:
                labels.append("differs with padding")
        if i in s["changed"]:
            labels.append("inconsistent")
        if i in s["limited"]:
            labels.append("cut short")
        return " · ".join(labels) or ("kept" if i in s["alone"] else "missed")

    def cell(data, j):
        value = escape(data["replies"][j - 1]) or "(empty)"
        return value + (" <b>[cut short]</b>" if j in data["limited"] else "")

    if "padding" in record:
        i = record["padding"]
        parts.append(
            f"<h2>Question {i} alone</h2><pre>{escape(pairs[i - 1][0])}</pre><p>Expected {escape(pairs[i - 1][1])}. Only the number of masked tokens on the left changes.</p>"
            f"<table><tr><th>Added</th><th>Original</th><th>{key.title()}</th></tr>"
        )
        for n in range(7):
            replies = [
                cell(record["arms"][k]["padded" if n else "alone"], n or i)
                for k in ("original", key)
            ]
            parts.append(
                f"<tr><th>{n}</th><td>{replies[0]}</td><td>{replies[1]}</td></tr>"
            )
        parts.append("</table><h2>All questions</h2>")
    order = sorted(
        range(1, len(pairs) + 1),
        key=lambda i: (
            i not in s["hidden"],
            all(i not in s["changes"][mode]["lost"] for mode in MODES),
            i not in s["changed"],
            i not in s["limited"],
            i in s["alone"],
        ),
    )
    ids = [i for batch in record["groups"] for i in batch]
    for i in order:
        q, answer = pairs[i - 1]
        batch = next(b for b in record["groups"] if i in b)
        group = (
            f"{len(batch)} copies of this question"
            if batch[0] == batch[-1]
            else "Batch order " + ", ".join(map(str, batch))
        )
        parts.append(
            f"<details{' open' if i == order[0] else ''}><summary>{i} · {flags(i)} · expected {escape(answer)}</summary>"
            f"<pre>{escape(q)}</pre><p>{group}</p>"
            "<table><tr><th>Model</th><th>Alone</th><th>Batch</th></tr>"
        )
        for k in ("original", key):
            run = record["arms"][k]
            copies = [cell(run["batch"], j) for j, n in enumerate(ids, 1) if n == i]
            responses = (
                copies[0] + f" × {len(copies)}"
                if len(copies) > 1 and len(set(copies)) == 1
                else "<br>".join(copies)
            )
            parts.append(
                f"<tr><th>{k.title()}</th><td>{cell(run['alone'], i)}</td><td>{responses}</td></tr>"
            )
        parts.append("</table></details>")
    return "\n".join(parts + ["</html>"])


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means the check found a loss, cutoff or inconsistent reply. Inspect index.html in your results folder.",
    )
    p.add_argument("model", type=Path, help="Local Transformers directory")
    p.add_argument(
        "--pack",
        type=Path,
        default=HERE / "pack.json",
        help="Your preserve.json or the default 60 questions",
    )
    change = p.add_mutually_exclusive_group()
    change.add_argument("--instruction", help=f"New system message (default: {ASK})")
    change.add_argument(
        "--adapter", type=Path, help="Saved Apostate adapter to test instead"
    )
    p.add_argument("--out", required=True, type=Path, help="New private results folder")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--focus",
        type=int,
        nargs="+",
        metavar="N",
        help="Retest these questions alone, padded to the batch width and in their original batches",
    )
    modes.add_argument(
        "--padding",
        type=int,
        metavar="N",
        help="Also repeat question N with 1 to 6 masked tokens on the left",
    )
    p.add_argument(
        "--compare-precision",
        action="store_true",
        help="Run bfloat16 then float32, one model at a time. Select questions with --focus or use all.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue a focused or precision run in the same results folder",
    )
    Compute.arguments(p)
    a = p.parse_args(argv)
    pairs = tests(a.pack)
    instruction = ASK if a.instruction is None and a.adapter is None else a.instruction
    if a.resume and not (a.compare_precision or a.focus):
        p.error("Use --resume with --focus or --compare-precision.")
    if a.compare_precision or a.focus:
        if a.padding is not None:
            p.error(
                "--compare-precision uses the actual batch width. Use --padding separately."
            )
        return replay(a, pairs, instruction)
    data = run(
        a.model,
        pairs,
        Compute.parse(a),
        a.out,
        edit=a.adapter,
        instruction=instruction,
        padding=a.padding,
    )
    scores = score(pairs, data)
    key = "adapter" if a.adapter else "instruction"
    publish(a.out / "scores.json", scores)
    output = a.out / "index.html"
    with output.open("x", encoding="utf-8") as f:
        f.write(page(pairs, data, scores, key))
    print(summary(scores[key]), output, sep="\n")
    return 0 if scores[key]["pass"] else 3


def replay(args, pairs, instruction):
    import gc
    from dataclasses import replace

    compute = Compute.parse(args)
    focus = args.focus or list(range(1, len(pairs) + 1))
    focused.select(groups(len(pairs), compute.batch_size), focus)
    runs = {}
    results = {}
    dtypes = ("bfloat16", "float32") if args.compare_precision else (compute.dtype,)
    out = args.out
    first = out / dtypes[0] if args.compare_precision else out
    if args.resume and (
        (out / "index.html").exists() or not (first / "settings.json").is_file()
    ):
        raise ValueError("Choose an unfinished run to resume.")
    if args.compare_precision:
        paths = [p for p in (args.model, args.adapter) if p is not None]
        if (out.exists() and not args.resume) or any(
            out.resolve().is_relative_to(p.resolve()) for p in paths
        ):
            raise ValueError("Choose a new results directory outside the inputs.")
        out.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    for dtype in dtypes:
        target = out / dtype if args.compare_precision else out
        print("Checking", dtype, flush=True)
        raw = run(
            args.model,
            pairs,
            replace(compute, dtype=dtype),
            target,
            resume=args.resume and target.exists(),
            edit=args.adapter,
            instruction=instruction,
            focus=focus,
        )
        runs[dtype] = raw
        results[dtype] = score(pairs, raw)
        gc.collect()
    change = (
        focused.compare(*runs.values(), *results.values())
        if args.compare_precision
        else {}
    )
    key = "adapter" if args.adapter else "instruction"
    issues = focused.issues(results, change, key)
    focused.keep(
        out / "scores.json",
        {"scores": results, "precision": change, "review": issues},
        args.resume,
    )
    output = out / "index.html"
    with output.open("x", encoding="utf-8") as f:
        f.write(focused.page(pairs, runs, results, change, key))
    print(
        "Review questions " + ", ".join(map(str, issues)) if issues else "Pass",
        output,
        sep="\n",
    )
    return 3 if issues else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
