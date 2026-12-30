# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a numeric study offline with local weights, saved replies or provider files."""

import argparse
from pathlib import Path

import commercial
from compute import Compute
from progress import publish, publish_bytes
from rerank import read


def provider_batch(questions, provider, model, tokens, *, request_ids=None):
    if provider not in ("openai", "anthropic", "gemini"):
        raise ValueError(
            "Choose openai, anthropic or gemini. Use --replies for other models."
        )
    return commercial.prepare(
        [q for group in zip(*questions, strict=True) for q in group],
        provider,
        model,
        tokens,
        request_ids=request_ids,
    )


def responses(batch, provider, model, lines, tokens, reported, columns):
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
    n, extra = divmod(len(ordered), columns)
    if not n or extra:
        raise ValueError("Expected complete rows for every view.")
    return [ordered[i::n] for i in range(n)], settings


def run(
    argv,
    description,
    report,
    private,
    limit,
    *,
    allow_holdout=False,
    instruction=None,
    compare=False,
    batch_size=18,
    save_scores=False,
    request_ids=None,
):
    study = report.study
    p = argparse.ArgumentParser(
        description=description,
        epilog="Exit 3 means at least one local repeat differed. Inspect the saved reader.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "model", type=Path, nargs="?", help="Local Qwen chat checkpoint folder"
    )
    src.add_argument(
        "--replies", type=Path, help="Saved responses with public prompt IDs"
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
    p.add_argument("--tokens", type=int, default=limit)
    if allow_holdout:
        p.add_argument(
            "--holdout", action="store_true", help="Use the fresh follow-up set."
        )
    if instruction:
        p.add_argument(
            "--instruction",
            help="Replace the labelled prompt for a local model. Use {a} and {b} for the two numbers.",
        )
    if compare:
        p.add_argument(
            "--adapter",
            type=Path,
            help="Compare a saved Apostate adapter with its local base",
        )
        p.add_argument(
            "--compare", type=Path, help="Compare --replies with a second response file"
        )
    Compute.arguments(p)
    p.set_defaults(batch_size=batch_size)
    args = p.parse_args(argv)
    if (args.cases or args.resume) and not args.model:
        raise ValueError("Custom cases and resume require local weights.")
    if (args.responses and not args.batch) or (
        args.reported_model and not args.responses
    ):
        raise ValueError("Use --batch with --responses to import provider results.")
    selection = {"holdout": True} if allow_holdout and args.holdout else {}
    if selection and args.cases:
        raise ValueError("Choose either --cases or --holdout.")
    cases = (
        study.validate(read(args.cases)) if args.cases else study.examples(**selection)
    )
    if instruction and args.instruction is not None:
        if not args.model:
            raise ValueError("Custom instructions require local weights.")
        cases = instruction(cases, args.instruction)
    options = {}
    if compare:
        if args.adapter and not args.model:
            raise ValueError("--adapter requires a local checkpoint.")
        if args.compare and not args.replies:
            raise ValueError("--compare requires --replies.")
        if args.adapter:
            options["edit"] = args.adapter
    dest = args.out
    index = dest / "index.html"
    settings = None
    data = None
    if args.batch:
        provider, model = args.batch
        batch = provider_batch(
            study.questions(cases),
            provider,
            model,
            args.tokens,
            request_ids=request_ids,
        )
        if not args.responses:
            publish_bytes(dest, commercial.export(batch, provider).encode())
            print(f"Wrote {len(batch)} requests to {dest}. No requests were sent.")
            return 0
        with args.responses.open(encoding="utf-8") as lines:
            rows, settings = responses(
                batch,
                provider,
                model,
                lines,
                args.tokens,
                args.reported_model,
                len(study.ARMS),
            )
        host = "imported"
    elif args.replies:
        rows = report.imported(args.replies, **selection)
        if compare and args.compare:
            selection["second"] = report.imported(args.compare)
        host = "imported"
    else:
        data = study.run(
            args.model,
            cases,
            Compute.parse(args),
            args.tokens,
            dest,
            args.resume,
            **options,
        )
        rows = list(
            report.pairs(data) if compare else report.base.pairs(data, study.ARMS)
        )
        settings = data["settings"]
        host = "local"
    scores, html = private(cases, host, rows, data=data, settings=settings, **selection)
    if data is None:
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(dest / "scores.json", scores)
        if settings:
            publish(dest / "provider.json", settings)
        print("Saved replies. Tokenization and repeats are unverified.")
    elif compare or save_scores:
        path = dest / "scores.json"
        if not (args.resume and path.exists() and read(path) == scores):
            publish(path, scores)
    if not (args.resume and index.exists() and index.read_bytes() == html.encode()):
        publish_bytes(index, html.encode())
    if data is not None:
        publish(dest / "run.json", data)
    print(index)
    return 3 if scores.get("misses") else 0
