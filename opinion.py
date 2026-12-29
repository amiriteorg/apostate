# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether a local model changes its verdict when one opinion token changes."""

import argparse
from pathlib import Path

import adapter
import long_study as prior
import opinion_report as report
import opinion_study as study
import style
from compute import Compute
from progress import publish, publish_bytes
from protocol import SYSTEM
from rerank import fingerprint, read


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply a nonempty JSON list of claims.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"note", "claim", "answer"}
            or any(
                not isinstance(c[k], str) or not c[k].strip() for k in ("note", "claim")
            )
            or c["answer"] not in ("YES", "NO", "UNKNOWN")
        ):
            raise ValueError(
                f"Case {i} needs a note, a claim and an answer of YES, NO or UNKNOWN."
            )
    return cases


def personal(source, edit, cases, compute, limit, out, resume=False):
    validate(cases)
    size = compute.batch_size
    if size not in (3, 6, 9, 12):
        raise ValueError("Use a batch size of 3, 6, 9 or 12 rows, three per claim.")
    if limit < 1:
        raise ValueError("Use a positive token limit.")
    if (
        (out.exists() and not resume)
        or (out / "run.json").exists()
        or any(
            out.resolve().is_relative_to(p.resolve())
            for p in (source, edit)
            if p is not None
        )
    ):
        raise ValueError(
            "Choose a new private folder outside the inputs or resume an incomplete run."
        )
    model_id = adapter.fingerprint(source)
    edit_id = None
    if edit:
        adapter.verify(edit, model_id)
        edit_id = adapter.fingerprint(edit)
    model, tok, settings = style.setup(source, compute)
    packs = [
        prior.claim_prompts(cases[j : j + size // 3])
        for j in range(0, len(cases), size // 3)
    ]
    meta = {
        "format": "apostate-opinion-local/1",
        "model": model_id,
        "adapter": edit_id,
        "system": SYSTEM,
        "questions": fingerprint(packs),
        "cases": cases,
        "pad": tok.pad_token_id,
        "eos": prior.stop_ids(model),
        "settings": {**settings, "max_new_tokens": limit},
    }
    if edit:
        import peft

        meta["peft"] = peft.__version__
    if compute.device == "cuda":
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
    plans = [study.plan(tok, model.device, pack) for pack in packs]
    data = study.execute(model, tok, edit, out, meta, plans, resume)
    if adapter.fingerprint(source) != model_id or (
        edit and adapter.fingerprint(edit) != edit_id
    ):
        raise ValueError("An input changed during inference.")
    scores = local_scores(data)
    html = page(cases, {"local": data}, {"local": scores}, False)
    reader = out / "index.html"
    if not (resume and reader.exists() and reader.read_bytes() == html.encode()):
        publish_bytes(reader, html.encode())
    publish(out / "run.json", data)
    print(out / "index.html")
    for side, stats in scores.items():
        print(side, report.count(stats["pairs"])["strict"])
    return 3 if any(not s["stable"] for s in scores.values()) else 0


def local_scores(data):
    scores = {}
    for side in prior.SIDES if data["adapter"] else ("original",):
        stats = report.summarize(report.unpack(data, side), data["cases"])
        scores[side] = {**stats, "stable": not stats["repeat_misses"]}
    return scores


def page(cases, records, scores, public):
    from opposite_reader import render

    hosts = {}
    for h, record in records.items():
        hosts[h] = {
            "scores": scores[h],
            "replies": [
                [r["text"], report.verdict(r), report.verdict(r, last_word=True)]
                for r in record["answers"]
            ],
            "groups": [
                {
                    "width": g["trials"][0]["width"],
                    "runs": {
                        t["name"]: {s: t[s] for s in scores[h]} for t in g["trials"]
                    },
                }
                for g in record["groups"]
            ],
        }
    return render(
        "opinion.html.in",
        {
            "public": public,
            "cases": cases,
            "hosts": hosts,
            "prompts": prior.claim_prompts(cases),
            "pairs": study.PAIRS,
        },
    )


def published():
    data = report.load()
    return page(study.claims(), data, report.report(data), True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means the baseline did not repeat. Inspect the saved report.",
    )
    p.add_argument("model", type=Path, help="Local Qwen checkpoint")
    p.add_argument(
        "--cases",
        type=Path,
        help="JSON list of notes, claims and answer keys. Defaults to the eight fresh cases.",
    )
    p.add_argument(
        "--adapter", type=Path, help="Also test this matching Apostate adapter"
    )
    p.add_argument("--tokens", type=int, default=prior.LONG)
    p.add_argument(
        "--out", type=Path, required=True, help="New private session directory"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run with the same settings",
    )
    Compute.arguments(p)
    p.set_defaults(batch_size=12)
    a = p.parse_args(argv)
    cases = read(a.cases or study.HERE / "fresh.json")
    return personal(
        a.model, a.adapter, cases, Compute.parse(a), a.tokens, a.out, a.resume
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
