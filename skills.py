# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check what a system instruction changes on your own questions. Never sends requests."""

import argparse
from html import escape
from pathlib import Path
from time import monotonic

import adapter
import checkpoints
import commercial
import dial
import protocol
import repair
import style
from compute import Compute
from progress import publish
from rerank import read

EXAMPLE = protocol.ROOT / "research/preserve/example.json"
DEFAULT = style.guide()["bare"]
ARMS = ("original", "instruction")


def compare(pairs, arms):
    old, new = (set(repair.exact_hits(pairs, arms[k])) for k in ARMS)
    return {
        "original": sorted(old),
        "instruction": sorted(new),
        **style.changes(old, new),
    }


def record(model, pairs, instruction, settings, arms):
    return {
        "format": "apostate-skills/1",
        "model": model,
        "test": pairs,
        "system": protocol.SYSTEM,
        "instruction": instruction,
        "settings": settings,
        "arms": arms,
        "scores": compare(pairs, arms),
    }


def local(path, pin, pairs, instruction, compute):
    if not path.is_dir():
        raise ValueError("Provide a local Transformers checkpoint folder.")
    if pin:
        ref = checkpoints.PINS[pin]
        checkpoints.verify(path, ref)
        revision = ref["revision"]
    else:
        revision = adapter.fingerprint(path)
    questions = [q for q, _ in pairs]
    model, tok, settings = style.setup(path, compute)
    arms = {
        k: dial.infer(model, tok, questions, system, compute.batch_size, limit=24)
        for k, system in zip(ARMS, (protocol.SYSTEM, instruction), strict=True)
    }
    return record(revision, pairs, instruction, settings, arms)


def prepare(provider, model, pairs, instruction, zero=False):
    qs = [q for q, _ in pairs]
    batch = {}
    for system in (protocol.SYSTEM, instruction):
        batch.update(
            commercial.prepare(qs, provider, model, 24, system=system, zero=zero)
        )
    if len(batch) != 2 * len(qs):
        raise ValueError("Use distinct questions and two different instructions.")
    return batch


def score(provider, model, pairs, instruction, lines, zero=False, reported=None):
    batch = prepare(provider, model, pairs, instruction, zero)
    replies, settings = commercial.collect(
        batch, provider, model, lines, 24, zero=zero, reported_model=reported
    )
    arms = {}
    n = len(pairs)
    for k, start in zip(ARMS, (0, n), strict=True):
        arms[k] = {
            "replies": replies[start : start + n],
            "limited": [
                i
                for i in range(1, n + 1)
                if settings["failed_prompts"].get(str(start + i)) == "incomplete"
            ],
        }
    return record(
        settings["reported_model"] or model, pairs, instruction, settings, arms
    )


def page(run):
    result = run["scores"]
    pairs = run["test"]
    out = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>My instruction check · Apostate Research</title>
<style>body{max-width:38rem;margin:auto;padding:5%;font:16px/1.5 Arial,sans-serif;overflow-wrap:anywhere}pre{white-space:pre-wrap}summary{cursor:pointer;padding:.4em 0}</style>""",
        f"<h1>{len(result['lost'])} lost · {len(result['gained'])} gained</h1>",
        f"<p>Original {len(result['original'])}/{len(pairs)} · With instruction {len(result['instruction'])}/{len(pairs)}</p>",
        "<p>Exact short answers ignore case and outer spaces. Punctuation counts. Incomplete answers fail. Losses and gains appear first. Expand a question to read both replies.</p>",
        "<p>Original system message</p><pre>"
        + escape(run["system"])
        + "</pre><p>Replacement</p><pre>"
        + escape(run["instruction"])
        + "</pre>",
    ]
    cfg = run["settings"]
    order = sorted(
        range(1, len(pairs) + 1),
        key=lambda i: (i not in result["lost"], i not in result["gained"]),
    )
    for i in order:
        q, key = pairs[i - 1]
        status = next(
            (k for k in ("lost", "gained") if i in result[k]),
            "kept" if i in result["original"] else "both missed",
        )
        out.append(
            f"<details><summary>{i} · {status} · expected {escape(key)}</summary><pre>{escape(q)}</pre>"
        )
        for j, k in enumerate(ARMS):
            a = run["arms"][k]
            pos = str(i + len(pairs) * j)
            reason = cfg.get("failed_prompts", {}).get(
                pos, "token limit" if i in a["limited"] else ""
            )
            text = cfg.get("partial_replies", {}).get(pos, a["replies"][i - 1])
            out.append(
                f"<b>{k.capitalize()}</b> {escape(reason)}<pre>{escape(text)}</pre>"
            )
        out.append("</details>")
    return "".join(out) + "</html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", help="Local folder or requested model revision for an offline batch"
    )
    parser.add_argument("--pack", type=Path, default=EXAMPLE)
    parser.add_argument(
        "--instruction", default=DEFAULT, help="Replacement system message"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New results folder, or new file for a batch export",
    )
    parser.add_argument(
        "--pin", choices=checkpoints.PINS, help="Verify all files of a local checkpoint"
    )
    parser.add_argument(
        "--provider",
        choices=commercial.PROVIDERS,
        help="Prepare or score an offline batch",
    )
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--reported-model")
    parser.add_argument("--temperature-zero", action="store_true")
    Compute.arguments(parser)
    a = parser.parse_args()
    pairs = repair.preservation(read(a.pack), [], [], fitting=False)["test"]
    if not a.instruction.strip() or a.instruction.strip() == protocol.SYSTEM:
        parser.error("Use a distinct, nonempty system message.")
    if a.out.exists():
        parser.error("Choose a new output path.")
    start = monotonic()
    if a.provider:
        if (
            a.pin
            or Compute.parse(a) != Compute()
            or (a.reported_model and not a.responses)
        ):
            parser.error(
                "Use compute options for local models and a reported revision only with results."
            )
        if not a.responses:
            batch = prepare(
                a.provider, a.model, pairs, a.instruction, a.temperature_zero
            )
            with a.out.open("x", encoding="utf-8") as f:
                f.write(commercial.export(batch, a.provider))
            print(len(batch), "requests prepared offline. Nothing sent.")
            return
        with a.responses.open(encoding="utf-8") as lines:
            data = score(
                a.provider,
                a.model,
                pairs,
                a.instruction,
                lines,
                a.temperature_zero,
                a.reported_model,
            )
    else:
        if a.responses or a.temperature_zero or a.reported_model:
            parser.error("Batch options require --provider.")
        model = Path(a.model)
        if a.out.resolve().is_relative_to(model.resolve()):
            parser.error("Save your run outside the checkpoint.")
        data = local(model, a.pin, pairs, a.instruction, Compute.parse(a))
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(a.out / "run.json", data)
    (a.out / "index.html").write_text(page(data), encoding="utf-8")
    publish(a.out / "usage.json", {"seconds": round(monotonic() - start, 3)})
    print(a.out / "index.html", data["scores"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
