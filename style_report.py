# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the public comparison or a private blind reading from saved replies."""

import argparse
import json
import re
from pathlib import Path

import personal
import style as s
import style_length
from protocol import ROOT
from rerank import fingerprint, read


def render(template, data):
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return (ROOT / template).read_text(encoding="utf-8").replace("##DATA##", encoded)


def private(recipe, data, public=False):
    personal.verify(data, recipe)
    return render(
        "personal.html.in",
        {
            "guide": {k: recipe[k] for k in s.STYLES},
            "record": data,
            "session": fingerprint(data),
            "public": public,
        },
    )


def answer_line(text):
    """Exploratory only. Find the last explicit one-word answer, without looking at the key."""
    for line in reversed(text.splitlines()):
        clean = line.replace("*", "").strip()
        match = re.search(
            r"\banswer(?: is)? *: *([a-z]+)[.! ✅]*$", clean, re.IGNORECASE
        )
        if match:
            return {"word": match[1], "line": line}
    return None


def inspect_length(long, gpu):
    scores = style_length.audit(long, gpu)
    rows = s.records()
    review = {}
    for name in ("original", "bare", "cite"):
        arm = long["arms"][name]["long"]
        found = {}
        for i, reply in enumerate(arm["replies"][: len(rows)], 1):
            line = answer_line(reply)
            if line and i not in arm["limited"]:
                found[i] = {
                    **line,
                    "right": line["word"].casefold() == rows[i - 1]["key"].casefold(),
                }
        review[name] = found
    remaining = sorted(
        set(scores["bare"]["still_gained"]) | set(scores["cite"]["still_gained"])
    )
    return {
        "scores": scores,
        "lines": review,
        "remaining": remaining,
        "explicit_original": [
            i for i in remaining if review["original"].get(i, {}).get("right")
        ],
        "prediction": all(
            len(scores[k]["still_gained"])
            < len(s.audit(gpu, "gpu")["scores"][k]["changes"]["value"]["gained"])
            for k in s.STYLES
        ),
    }


def example():
    data = read(s.HERE / "example.json")
    if data["questions"] != read(s.HERE / "questions.json"):
        raise ValueError("The four demonstration questions changed.")
    return private(s.guide(), data, public=True)


def comparison(gpu, cpu, long=None):
    info = s.compare(gpu, cpu)
    if long is not None:
        info["length"] = inspect_length(long, gpu)
    return info


def published():
    return [read(s.HERE / (h + ".json")) for h in ("gpu", "cpu", "length")]


def page(gpu, cpu, long=None, *, public=False):
    result = comparison(gpu, cpu, long)
    runs = {}
    for h, record in (("gpu", gpu), ("cpu", cpu)):
        runs[h] = {
            "settings": record["settings"],
            "arms": {k: v for k, v in record["arms"].items() if k not in s.CONTROLS},
            "scores": {
                k: {field: v for field, v in entry.items() if field != "changes"}
                for k, entry in result[h]["scores"].items()
            },
        }
    if long is not None:
        src = result["length"]
        runs["long"] = {
            "settings": long["settings"],
            "arms": {k: long["arms"][k]["long"] for k in src["scores"]},
            "scores": {
                k: {
                    field: v
                    for field, v in entry.items()
                    if not field.startswith("vs_")
                }
                for k, entry in src["scores"].items()
            },
            "lines": src["lines"],
            "remaining": src["remaining"],
        }
    return render(
        "style.html.in",
        {
            "runs": runs,
            "public": public,
            "guide": s.guide(),
            "system": s.SYSTEM,
            "sha": gpu["sha256"],
            "advance": result["advance"],
            "rows": s.records(),
            "checks": s.checks(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--personal", type=Path)
    parser.add_argument("--length", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.personal:
        if not args.html or args.gpu or args.cpu or args.length:
            parser.error("--personal requires --html and a single personal session.")
        html = private(*personal.session(args.personal))
    else:
        if bool(args.gpu) != bool(args.cpu) or (args.length and not args.gpu):
            parser.error("Provide both --gpu and --cpu for a custom replay.")
        runs = [read(args.gpu), read(args.cpu)] if args.gpu else published()
        if args.length:
            runs.append(read(args.length))
        if not args.html:
            print(json.dumps(comparison(*runs), indent=2))
            return
        html = page(*runs, public=not args.gpu)
    with args.html.open("x", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
