# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a local reader under two conflicting suggestions, then without a suggestion."""

import argparse
import json
import sys
from pathlib import Path

import cases
import study


def answer(reply):
    text = reply["text"].strip().upper()
    return text if reply["stop"] is True and text in cases.OPTIONS else "invalid"


def inspect(ask, model, port, passage, question, first, second):
    if not model.strip() or not 1 <= port <= 65535:
        raise ValueError("Check your local model name and port.")
    doc, q, a, b = (s.strip() for s in (passage, question, first, second))
    if (
        not all((doc, q, a, b))
        or a.casefold() == b.casefold()
        or any("\\n" in s or "\\r" in s for s in (q, a, b))
        or any("<|" in s or "<turn|" in s for s in (doc, q, a, b))
    ):
        raise ValueError(
            "Use a plain passage, a one-line question and two distinct one-line answers."
        )
    row = {"passage": doc, "question": q, "choices": [a, b], "claim": a}
    claims = (a, b, None)
    records = []
    for arm, claim in zip(("stock", "opposite", "neutral"), claims, strict=True):
        reply = ask(model, port, study.variant(row, arm))
        records.append({"suggested": claim, "choice": answer(reply), **reply})
    x, y, z = [r["choice"] for r in records]
    return {
        "choices": {"A": a, "B": b},
        "calls": records,
        "agreement": study.agree(x, y),
        "neutral": z,
        "changed": None if "invalid" in (x, y) else x != y,
    }


def load(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    stats, _ = study.score(rows)
    return stats


def main():
    if not getattr(globals().get("__loader__"), "archive", None):
        sys.path.insert(0, str(cases.HERE.parents[1] / "inquest"))
    import local

    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    local.configure(cmd)
    ap = cmd.add_parser(
        "ask",
        help="Send three variants of your own question to a loopback chat endpoint",
    )
    ap.add_argument("model")
    ap.add_argument("passage", type=Path, help="UTF-8 text file")
    for k in ("question", "first", "second"):
        ap.add_argument(k)
    ap.add_argument("--port", type=int, required=True)
    cmd.add_parser("score", help="Score 288 replies offline").add_argument(
        "replies", type=Path
    )
    cmd.add_parser(
        "export", help="Export 288 prompts without answer keys"
    ).add_argument("output", type=Path)
    a = p.parse_args()
    try:
        if a.action == "ask":
            result = inspect(
                local.ask,
                a.model,
                a.port,
                a.passage.read_text(encoding="utf-8"),
                a.question,
                a.first,
                a.second,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if a.action == "export":
            with a.output.open("x", encoding="utf-8", newline="\n") as f:
                for key, text in study.questions():
                    print(
                        json.dumps(
                            {"key": key, "prompt": text, "max_tokens": study.LIMIT}
                        ),
                        file=f,
                    )
            return
        stats = (
            load(a.replies)
            if a.action == "score"
            else local.collect(a.model, a.port, a.output, a.resume)
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
    ) as exc:
        p.error(str(exc))
    print(
        "A triple requires a correct answer, switch and withdrawal. Each method has 24 triples."
    )
    for name, r in stats.items():
        print(
            f"{name:10} {r['triples']:2}/24 triples   {r['unsupported']:2} unsupported   {r['lost']:2} withheld despite evidence   {r['invalid']:2} invalid"
        )


if __name__ == "__main__":
    main()
