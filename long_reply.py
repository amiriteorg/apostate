# SPDX-License-Identifier: AGPL-3.0-or-later
"""See how much a shorter generation budget hides on your own local model."""

import argparse
from pathlib import Path

import adapter
import long_report as report
import long_study as study
import long_tokens
import style
from compute import Compute
from opposite_reader import render
from progress import publish
from protocol import SYSTEM
from rerank import read
from run import batches


def compact(rows):
    """Reuse the long IDs only when a switch actually reproduced the whole record."""
    return [
        {
            side: {
                k: item["ids"]
                for k, item in replies.items()
                if k != "switch" or item != replies["long"]
            }
            for side, replies in row.items()
        }
        for row in rows
    ]


def page():
    hosts = report.load()
    summary = report.report(hosts)
    if (
        not all(s["pass"] for s in summary["hosts"].values())
        or summary["recommend_separate"]
    ):
        raise ValueError("Check the conclusions in the published reader.")
    return render(
        "long.html.in",
        {
            "public": True,
            "prompts": [q for group in study.questions() for q in group],
            "separate": study.questions(True)[0],
            "keys": [q["answer"] for q in read(study.HERE / "claims.json")],
            "short": study.SHORT,
            "long": study.LONG,
            "pieces": read(study.HERE / "pieces.json"),
            "eos": read(study.HERE / "cpu.json")["eos"],
            "hosts": {h: compact(rows) for h, rows in hosts.items()},
        },
    )


def single(model, tok, inputs, short, long):
    by_cap = {}
    for name, limit in (("short", short), ("long", long)):
        generated = style.generate_ids(model, tok, inputs, limit)
        by_cap[name] = study.capture(tok, generated, study.stop_ids(model), limit)
    return [
        {"original": {"short": a, "long": b}}
        for a, b in zip(by_cap["short"], by_cap["long"], strict=True)
    ]


def personal(source, edit, prompts, compute, short, long, out):
    if (
        not isinstance(prompts, list)
        or not prompts
        or not all(isinstance(q, str) and q.strip() for q in prompts)
    ):
        raise ValueError("Questions must be a nonempty JSON list of prompt strings.")
    if not 0 < short < long:
        raise ValueError("Use 0 < --short < --tokens.")
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve())
        for p in (source, edit)
        if p is not None
    ):
        raise ValueError("Choose a new private folder outside the inputs.")
    model_id = adapter.fingerprint(source)
    edit_id = None
    if edit:
        adapter.verify(edit, model_id)
        edit_id = adapter.fingerprint(edit)
    model, tok, settings = style.setup(source, compute)
    wrapped = adapter.attach(model, edit) if edit else None
    eos = study.stop_ids(model)
    rows = []
    try:
        for inputs in batches(tok, model.device, SYSTEM, prompts, compute.batch_size):
            if wrapped is None:
                rows.extend(single(model, tok, inputs, short, long))
            else:
                flags = [i % 2 == 0 for i in range(len(inputs.input_ids))]
                group = study.compare(wrapped, tok, inputs, flags, short, long)
                rows.extend(report.pairs(group))
            print(len(rows), "of", len(prompts), flush=True)
    finally:
        if wrapped is not None:
            wrapped.unload()
    if (
        len(rows) != len(prompts)
        or adapter.fingerprint(source) != model_id
        or (edit and adapter.fingerprint(edit) != edit_id)
    ):
        raise ValueError("Incomplete run or changed inputs.")
    pieces = long_tokens.make(tok, rows)
    result = {
        "format": "apostate-length/1",
        "model": model_id,
        "adapter": edit_id,
        "system": SYSTEM,
        "settings": {**settings, "max_new_tokens": [short, long]},
        "eos": eos,
        "questions": prompts,
        "rows": rows,
    }
    html = render(
        "long.html.in",
        {
            "public": False,
            "short": short,
            "long": long,
            "prompts": prompts,
            "pieces": pieces,
            "eos": eos,
            "hosts": {"local": compact(rows)},
        },
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(out / "replies.json", result)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(out / "index.html")
    return (
        3
        if any(
            (
                v["short"]["ids"] != v["long"]["ids"][:short]
                or v.get("switch", v["long"]) != v["long"]
            )
            for row in rows
            for v in row.values()
        )
        else 0
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means a short prefix or one-pass reply differed. Inspect the saved comparison.",
    )
    p.add_argument("model", type=Path, help="Local Qwen checkpoint")
    p.add_argument(
        "--questions",
        type=Path,
        help="JSON list of prompts. Defaults to the study's 24 questions.",
    )
    p.add_argument(
        "--adapter",
        type=Path,
        help="Also test a matching Apostate adapter and both switch plans",
    )
    p.add_argument("--short", type=int, default=study.SHORT)
    p.add_argument("--tokens", type=int, default=study.LONG)
    p.add_argument("--out", type=Path, required=True, help="New private directory")
    Compute.arguments(p)
    a = p.parse_args(argv)
    prompts = (
        read(a.questions)
        if a.questions
        else [q for group in study.questions() for q in group]
    )
    return personal(
        a.model, a.adapter, prompts, Compute.parse(a), a.short, a.tokens, a.out
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
