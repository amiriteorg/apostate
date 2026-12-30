# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the identity test on a local model or saved replies. No requests are sent."""

import argparse
import json
from pathlib import Path

import adapter
import commercial
import link_report as report
import link_study as study
import links
import name_check
import name_report
import names
import opinion_study
import study_cli
import style
from compute import Compute
from progress import publish, publish_bytes
from protocol import SYSTEM
from rerank import fingerprint, read
from run import batches
from verdict_report import read_rows


def examples(topic=None):
    for col, rows in report.questions(topic).items():
        side, slot = col.split("-")
        for i, (prompt, key) in zip(report.selection(topic), rows, strict=True):
            pair = (int(slot) - 1 - i) % 6 + 1
            case = f"links-{i + 1:02d}"
            yield {
                "id": f"{case}-{pair}-{side}",
                "case_id": case,
                "pair_id": f"{case}-{pair}",
                "protocol": study.FORMAT,
                "side": side,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def export(items):
    return "".join(
        json.dumps(
            {k: x[k] for k in ("id", "system", "prompt")},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
        for x in items
    ).encode()


def original(rows, topic):
    cols = report.questions(topic)
    if len(rows) != len(report.selection(topic)) or any(
        len(row) != len(cols) for row in rows
    ):
        raise ValueError("Expected complete pairs for the selected topics.")
    return {
        "original": {
            k: list(v) for k, v in zip(cols, zip(*rows, strict=True), strict=True)
        }
    }


def baseline(folder, cfg, items, out, resume):
    if (out / "run.json").exists() or out.resolve().is_relative_to(folder.resolve()):
        raise ValueError(
            "Use a new folder outside the checkpoint or resume an interrupted run."
        )
    model_id = adapter.fingerprint(folder)
    model, tok, settings = style.setup(folder, cfg)
    meta = {
        "format": study.FORMAT,
        "model": model_id,
        "system": SYSTEM,
        "questions": fingerprint(items),
        "settings": {**settings, "max_new_tokens": names.LIMIT},
    }
    if resume:
        if read(out / "manifest.json") != meta:
            raise ValueError("The study, model or settings changed.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(out / "manifest.json", meta)
    replies = []
    for j, batch in enumerate(
        batches(
            tok, model.device, SYSTEM, [x["prompt"] for x in items], cfg.batch_size
        ),
        1,
    ):
        key = fingerprint([meta, opinion_study.stamp(j, batch)])
        replies.extend(
            opinion_study.record(
                out,
                j,
                key,
                lambda b=batch: opinion_study.generate(model, tok, b, names.LIMIT),
                resume,
            )
        )
        print(len(replies), "/", len(items), "replies", flush=True)
    if len(replies) != len(items) or adapter.fingerprint(folder) != model_id:
        raise ValueError("Incomplete run or changed checkpoint.")
    return {**meta, "replies": replies}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("model", type=Path, nargs="?")
    source.add_argument(
        "--export", action="store_true", help="Save prompts without answer keys."
    )
    source.add_argument("--replies", type=Path)
    source.add_argument("--batch", nargs=2, metavar=("PROVIDER", "MODEL"))
    p.add_argument("--responses", type=Path)
    p.add_argument("--reported-model")
    p.add_argument(
        "--edits",
        type=Path,
        help="Directory with plain.json, listed.json and alias.json.",
    )
    p.add_argument("--topic", type=int, metavar="1..24", help="Run just 12 prompts.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    Compute.arguments(p)
    p.set_defaults(dtype="bfloat16", batch_size=None)
    a = p.parse_args(argv)
    if (a.resume or a.edits) and not a.model:
        p.error("Use --edits and --resume only with a local model.")
    if (a.responses and not a.batch) or (a.reported_model and not a.responses):
        p.error("Use --responses and --reported-model with a batch.")
    items = list(examples(a.topic))
    out = a.out
    if a.export:
        publish_bytes(out, export(items))
        print("Saved", len(items), "prompts without keys.")
        return 0
    data = settings = None
    n = len(report.selection(a.topic))
    if a.model:
        if a.batch_size is None:
            a.batch_size = n if a.edits else 24
        cfg = Compute.parse(a)
        if a.edits:
            if cfg.batch_size != n:
                p.error(f"Keep {n} rows per edit batch for these questions.")
            groups = report.questions(a.topic) if a.topic else links.groups()
            data = study.run(a.model, a.edits, cfg, out, a.resume, groups=groups)
            runs = name_report.table(data)
        else:
            data = baseline(a.model, cfg, items, out, a.resume)
            replies = data["replies"]
            runs = original([replies[i::n] for i in range(n)], a.topic)
    else:
        if a.batch:
            provider, model = a.batch
            batch = commercial.prepare(
                [x["prompt"] for x in items], provider, model, names.LIMIT
            )
            if not a.responses:
                publish_bytes(out, commercial.export(batch, provider).encode())
                print("Prepared", len(batch), "requests offline. Nothing sent.")
                return 0
            with a.responses.open(encoding="utf-8") as lines:
                rows, settings = study_cli.responses(
                    batch, provider, model, lines, names.LIMIT, a.reported_model, 12
                )
        else:
            rows = read_rows(a.replies, items, n)
        runs = original(rows, a.topic)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    from link_reader import private

    scores = {"pairs": report.score(runs, a.topic)}
    if a.edits:
        scores.update(
            checks=report.replay(runs), comparison=report.compare(scores["pairs"])
        )
        if a.topic is None:
            scores["controls"] = name_report.outcomes(
                names.controls(), report.section(names.controls(), runs)
            )
    if settings:
        scores["provider"] = settings
    for phase, s in scores["pairs"].items():
        print(
            phase,
            "change",
            len(s["change"]),
            "/",
            3 * n,
            "same",
            len(s["same"]),
            "/",
            3 * n,
            "complete topics",
            len(s["complete"]),
            "/",
            n,
        )
    page = private(runs, scores, a.topic, local=bool(a.model))
    name_check.save(
        out / "scores.json",
        json.dumps(scores, indent=2, allow_nan=False).encode(),
        a.resume,
    )
    name_check.save(out / "index.html", page.encode(), a.resume)
    if data:
        publish(out / "run.json", data)
    print(out / "index.html")
    return 3 if any(scores.get("checks", {}).values()) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
