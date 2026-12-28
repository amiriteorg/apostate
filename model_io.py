# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared local inference and offline batch input for paired experiments."""

from pathlib import Path

import commercial
from compute import Compute
from protocol import SYSTEM


def commands(sub):
    local = sub.add_parser(
        "local", help="Test any installed Ollama model or local Transformers directory."
    )
    local.add_argument(
        "--hf", action="store_true", help="Use local Transformers weights."
    )
    local.add_argument(
        "--adapter", type=Path, help="A compatible local Apostate adapter."
    )
    Compute.arguments(local)
    batch = sub.add_parser(
        "batch", help="Write requests or score a response file offline."
    )
    batch.add_argument("provider", choices=commercial.PROVIDERS)
    batch.add_argument("--zero", action="store_true")
    batch.add_argument("--responses", type=Path)
    batch.add_argument("--reported-model")
    for p in (local, batch):
        p.add_argument("model")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--html", type=Path, help="Also write a private offline reader.")
        p.add_argument("--tokens", type=int, default=12)
        p.add_argument("--pack", type=Path)
    return local, batch


def collect(args, qs, *, observe=None, checks=()):
    """No provider client. Local inference or import of a completed response file."""
    for p in (args.out, args.html):
        if p is not None and p.exists():
            raise FileExistsError(f"Choose a new file. {p} exists.")
    if args.html and args.out.resolve() == args.html.resolve():
        raise ValueError("Use separate paths for JSON and HTML.")
    if args.action == "batch":
        batch = commercial.prepare(
            qs, args.provider, args.model, args.tokens, zero=args.zero
        )
        if not args.responses:
            if args.reported_model or args.html:
                raise ValueError("--reported-model and --html require --responses.")
            with args.out.open("x", encoding="utf-8") as f:
                f.write(commercial.export(batch, args.provider))
            print(len(batch), "requests prepared offline. Nothing sent.")
            return
        with args.responses.open(encoding="utf-8") as f:
            replies, settings = commercial.collect(
                batch,
                args.provider,
                args.model,
                f,
                args.tokens,
                zero=args.zero,
                reported_model=args.reported_model,
            )
        name = settings["reported_model"] or args.model
    else:
        import run

        if args.hf:
            import adapter

            path = Path(args.model)
            if not path.is_dir():
                raise ValueError("Provide a local model directory.")
            for p in (args.out, args.html):
                if p and any(
                    p.resolve().is_relative_to(root.resolve())
                    for root in (path, args.adapter)
                    if root
                ):
                    raise ValueError("Save reports outside the model and adapter.")
            base = adapter.fingerprint(path)
            replies, settings = next(
                run.hf(
                    path,
                    [SYSTEM],
                    qs,
                    compute=Compute.parse(args),
                    adapter=args.adapter,
                    tokens=args.tokens,
                    observe=observe,
                    checks=checks,
                )
            )
            settings["base_sha256"] = base
            name = path.resolve().name + (" + adapter" if args.adapter else "")
        else:
            if args.adapter:
                raise ValueError("--adapter requires --hf.")
            replies, settings = next(
                run.ollama(args.model, [SYSTEM], qs, tokens=args.tokens)
            )
            name = args.model
    return name, replies, settings
