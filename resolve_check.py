# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask about two names locally, export a test or inspect saved replies offline."""

import argparse
import json
from pathlib import Path

import commercial
import name_check
import names
import opinion_study
import resolve
import resolve_report as report
import resolve_study as study
import study_cli
import style
from compute import Compute
from link_check import export
from progress import publish_bytes
from protocol import SYSTEM
from run import batches
from verdict_report import read_rows


def examples(topic=None):
    for col, rows in report.questions(topic).items():
        kind, side, probe = col.split("-")
        for i, (prompt, key) in zip(report.indices(topic), rows, strict=True):
            case = f"resolve-{i + 1:02d}"
            yield {
                "id": f"{case}-{col}",
                "case_id": case,
                "pair_id": f"{case}-{kind}",
                "side": side,
                "probe": probe,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def ask(record, alias, a, b, claim, generate):
    """Ask with no key or reference verdict, using a fresh chat for each call."""
    if (
        not record.strip()
        or not claim.strip()
        or any(not x or x.strip() != x or "\n" in x for x in (a, b, alias))
        or len({alias, a, b}) != 3
    ):
        raise ValueError("Provide a record, a claim and three different names.")
    replies = []

    def query(text):
        row = generate(text)
        replies.append({"prompt": text, "reply": row})
        return row

    who = query(resolve.identity_prompt(record, alias, a, b))
    verdict = report.select(
        (a, b), who, lambda chosen: query(names.prompt(record, f"{chosen} {claim}"))
    )
    return {"answer": verdict, "calls": replies}


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("model", type=Path, nargs="?")
    source.add_argument(
        "--export", action="store_true", help="Save prompts without answer keys."
    )
    source.add_argument("--replies", type=Path)
    source.add_argument("--batch", nargs=2, metavar=("PROVIDER", "MODEL"))
    p.add_argument("--responses", type=Path)
    p.add_argument("--reported-model")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path)
    Compute.arguments(p)
    p.set_defaults(dtype="bfloat16", batch_size=24)
    return p


def parse(p, argv):
    a = p.parse_args(argv)
    if a.resume and not a.model:
        p.error("Resume works with a local model.")
    if (a.responses and not a.batch) or (a.reported_model and not a.responses):
        p.error("Use --responses and --reported-model with a batch.")
    return a


def collect(a, experiment, groups, items):
    out = a.out
    if a.export:
        publish_bytes(out, export(items))
        print("Saved", len(items), "prompts without keys.")
        return None
    data = settings = None
    n = len(next(iter(groups.values())))
    if a.model:
        data = study.run(
            a.model,
            Compute.parse(a),
            out,
            a.resume,
            groups=groups,
            modes=("batch",),
            study=experiment,
        )
        run = data["runs"]["batch"]
    else:
        if a.batch:
            provider, model = a.batch
            batch = commercial.prepare(
                [x["prompt"] for x in items], provider, model, experiment.LIMIT
            )
            if not a.responses:
                publish_bytes(out, commercial.export(batch, provider).encode())
                print("Prepared", len(batch), "requests offline. Nothing sent.")
                return None
            with a.responses.open(encoding="utf-8") as lines:
                rows, settings = study_cli.responses(
                    batch,
                    provider,
                    model,
                    lines,
                    experiment.LIMIT,
                    a.reported_model,
                    len(groups),
                )
        else:
            rows = read_rows(a.replies, items, n)
        run = dict(zip(groups, map(list, zip(*rows, strict=True)), strict=True))
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    return run, data, settings


def save(a, scores, page, data, settings):
    out = a.out
    if settings:
        scores["provider"] = settings
    name_check.save(
        out / "scores.json",
        json.dumps(scores, indent=2, allow_nan=False).encode(),
        a.resume,
    )
    name_check.save(out / "index.html", page.encode(), a.resume)
    if data:
        name_check.save(out / "run.json", json.dumps(data, indent=2).encode(), a.resume)
    return 0


def ask_local(a, query, limit):
    model, tok, _ = style.setup(a.model, Compute.parse(a))

    def generate(text):
        inputs = next(batches(tok, model.device, SYSTEM, [text], 1))
        return opinion_study.generate(model, tok, inputs, limit)[0]

    result = query(*a.ask, generate)
    print(json.dumps(result, indent=2))
    return 0 if result["answer"] else 3


def main(argv=None):
    p = arguments(__doc__)
    p.add_argument(
        "--ask", nargs=5, metavar=("RECORD", "ALIAS", "FIRST", "SECOND", "PREDICATE")
    )
    p.add_argument("--topic", type=int, metavar="1..24", help="Run just 16 prompts.")
    a = parse(p, argv)
    if a.ask:
        if not a.model or a.resume or a.out or a.topic is not None:
            p.error("Use --ask alone with a local model.")
        return ask_local(a, ask, resolve.LIMIT)
    if not a.out:
        p.error("Choose an output path with --out.")
    saved = collect(a, resolve, report.questions(a.topic), list(examples(a.topic)))
    if saved is None:
        return 0
    run, data, settings = saved
    n = len(report.indices(a.topic))
    from resolve_reader import private

    scores = report.score(run, a.topic)
    for k in report.METHODS:
        s = scores[k]
        print(
            k,
            len(s["correct"]),
            "/",
            4 * n,
            "change pairs",
            len(s["change"]),
            "/",
            n,
            "same pairs",
            len(s["same"]),
            "/",
            n,
        )
    page = private(run, scores, a.topic, local=bool(a.model))
    return save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
