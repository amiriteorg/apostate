# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the neutral wording comparison on local weights or saved replies, entirely offline."""

import argparse
from pathlib import Path

import commercial
import neutral_report as report
import neutral_study as study
from compute import Compute
from opposite_reader import render
from progress import publish, publish_bytes
from rerank import read


def page(cases, scores, replies, *, public=False, settings=None):
    """The reader includes all text and derives no verdicts of its own."""
    return render(
        "neutral.html.in",
        {
            "public": public,
            "cases": cases,
            "scores": scores,
            "prompts": study.questions(cases),
            "system": study.runner.SYSTEM,
            "arms": study.ARMS,
            "words": study.WORDS,
            "settings": settings or {},
            "evidence": [
                {
                    k: [study.satisfies(c, v) for v in c["options"][k]]
                    for k in study.LETTERS
                }
                for c in cases
            ],
            "replies": {
                h: [[v["text"] for v in row] for row in rows]
                for h, rows in replies.items()
            },
        },
    )


def published():
    data = report.load()
    return page(
        study.examples(),
        report.report(data),
        {h: report.base.pairs(d, study.ARMS) for h, d in data.items()},
        public=True,
    )


def private(cases, host, rows, *, data=None, settings=None):
    scores = report.summary(cases, rows, data)
    result = {"keys": report.truth(cases), "hosts": {host: scores}}
    return scores, page(cases, result, {host: rows}, settings=settings)


def provider_batch(cases, provider, model, tokens):
    if provider not in ("openai", "anthropic", "gemini"):
        raise ValueError(
            "Choose openai, anthropic or gemini. Use --replies for other models."
        )
    questions = study.questions(cases)
    return commercial.prepare(
        [q for group in zip(*questions, strict=True) for q in group],
        provider,
        model,
        tokens,
    )


def responses(batch, provider, model, lines, tokens, reported=None):
    texts, settings = commercial.collect(
        batch, provider, model, lines, tokens, reported_model=reported
    )
    ordered = []
    for i, text in enumerate(texts, 1):
        status = settings["failed_prompts"].get(str(i))
        ordered.append(
            {
                "text": settings["partial_replies"].get(str(i), text),
                "limited": status == "incomplete",
                "status": status,
            }
        )
    n = len(ordered) // len(study.ARMS)
    return [ordered[i::n] for i in range(n)], settings


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means at least one local repeat differed. Inspect the saved reader.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "model", type=Path, nargs="?", help="Local Qwen chat checkpoint folder"
    )
    src.add_argument(
        "--replies", type=Path, help="162 saved responses with public prompt IDs"
    )
    src.add_argument(
        "--batch",
        nargs=2,
        metavar=("PROVIDER", "MODEL"),
        help="Prepare offline files for openai, anthropic or gemini",
    )
    p.add_argument(
        "--responses",
        type=Path,
        help="Score returned batch results instead of writing requests",
    )
    p.add_argument(
        "--reported-model",
        help="Exact provider revision when the requested model was an alias",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New session directory, or new file for batch export",
    )
    p.add_argument(
        "--cases", type=Path, help="Your own numeric claims for a local model"
    )
    p.add_argument(
        "--resume", action="store_true", help="Continue a saved, incomplete local run"
    )
    p.add_argument("--tokens", type=int, default=study.runner.LONG)
    Compute.arguments(p)
    p.set_defaults(batch_size=18)
    args = p.parse_args(argv)
    if (args.cases or args.resume) and not args.model:
        raise ValueError("Custom cases and resume require local weights.")
    if (args.responses and not args.batch) or (
        args.reported_model and not args.responses
    ):
        raise ValueError("Use --batch with --responses to import provider results.")
    cases = study.validate(read(args.cases)) if args.cases else study.examples()
    dest = args.out
    index = dest / "index.html"
    settings = None
    data = None
    if args.batch:
        provider, model = args.batch
        batch = provider_batch(cases, provider, model, args.tokens)
        if not args.responses:
            publish_bytes(dest, commercial.export(batch, provider).encode())
            print(f"Wrote {len(batch)} requests to {dest}. No requests were sent.")
            return 0
        with args.responses.open(encoding="utf-8") as lines:
            rows, settings = responses(
                batch, provider, model, lines, args.tokens, args.reported_model
            )
        host = "imported"
    elif args.replies:
        rows = report.imported(args.replies)
        host = "imported"
    else:
        data = study.run(
            args.model, cases, Compute.parse(args), args.tokens, dest, args.resume
        )
        rows = list(report.base.pairs(data, study.ARMS))
        settings = data["settings"]
        host = "local"
    scores, html = private(cases, host, rows, data=data, settings=settings)
    if data is None:
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(dest / "scores.json", scores)
        if settings:
            publish(dest / "provider.json", settings)
        print("Saved replies. Tokenization and repeats are unverified.")
    if not (args.resume and index.exists() and index.read_bytes() == html.encode()):
        publish_bytes(index, html.encode())
    if data is not None:
        publish(dest / "run.json", data)
    print(index)
    return 3 if scores.get("misses") else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
