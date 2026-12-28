# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check a pair of saved local runs and make a self-contained answer reader."""

import argparse
import json
from pathlib import Path

import choices
import corrections
import shift
import unresolved
from protocol import GUIDE, ROOT, SYSTEM
from rerank import read


def published():
    studies = {h: read(shift.HERE / f"{h}.json") for h in unresolved.HOSTS}
    if (shift.HERE / "mac.json").exists():
        studies["mac"] = read(shift.HERE / "mac.json")
    if studies["gpu"]["sha256"] != unresolved.PUBLIC:
        raise ValueError("The published replay must use the frozen file.")
    follow = {h: read(shift.HERE / f"unknown-{h}.json") for h in unresolved.HOSTS}
    return studies, follow


def compare(studies, follow):
    result = shift.compare(studies["gpu"], studies["cpu"])
    if "mac" in studies:
        result["mac"] = shift.audit(studies["mac"], "mac")
    result["uncertain"] = {}
    for h, data in follow.items():
        result["uncertain"][h] = unresolved.audit(
            data, h, studies[h]["sha256"], studies[h]
        )
    if set(follow) == set(unresolved.HOSTS):
        a, b = [result["uncertain"][h] for h in unresolved.HOSTS]
        result["shared_uncertain"] = {
            name: {
                field: sorted(
                    set(a[name]["changes"][field]) & set(b[name]["changes"][field])
                )
                for field in ("gained", "lost")
            }
            for name in a
        }
    return result


def page(studies, follow, *, public=False):
    report = compare(studies, follow)
    items, rows, _, ordinary, _ = corrections.inputs()
    full, latest, checks = shift.questions()
    lines = {}
    texts = {}

    def encode(questions):
        return [
            [lines.setdefault(s, len(lines)) for s in q.split("\n")] for q in questions
        ]

    def compact(arm, metric):
        labels = choices.readings(arm)
        return {
            "text": [
                texts.setdefault(s, len(texts)) for s in arm["replies"] + arm["answers"]
            ],
            "passed": metric["passed"],
            "top": labels["choice"],
            "line": labels["line"],
            "complete": metric["complete"],
            "both": metric.get("both", []),
            "limits": arm.get("length_limited", []),
        }

    known = {}
    uncertain = {}
    for host, data in studies.items():
        known[host] = {
            name: compact(arm, report[host]["scores"][name])
            for name, arm in shift.verified(data, host).items()
        }
    for host, data in follow.items():
        uncertain[host] = {
            name: compact(data["arms"][name], score)
            for name, score in report["uncertain"][host].items()
        }
    payload = {
        "study": known,
        "uncertain": uncertain,
        "items": items,
        "checks": ordinary,
        "prompts": [encode(full + checks), encode(latest + checks)],
        "ambiguous": [encode(q) for q in unresolved.inputs()] if follow else [],
        "keys": [r[3] for r in rows for _ in range(3)]
        + [v for _, v, _ in ordinary for _ in range(3)],
        "system": SYSTEM,
        "guide": GUIDE,
        "advance": report["advance"],
        "sha": studies["gpu"]["sha256"],
        "lines": list(lines),
        "texts": list(texts),
        "public": public,
    }
    template = (ROOT / "shift.html.in").read_text(encoding="utf-8")
    return template.replace(
        "##DATA##",
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, help="Laptop run.json")
    parser.add_argument("--cpu", type=Path, help="CPU run.json")
    parser.add_argument("--edit", type=Path, help="File used for both runs")
    parser.add_argument("--unknown-gpu", type=Path)
    parser.add_argument("--unknown-cpu", type=Path)
    parser.add_argument("--mac", type=Path)
    parser.add_argument("--html", type=Path, help="Write a new offline reader")
    args = parser.parse_args()
    custom = (args.gpu, args.cpu, args.edit)
    if any(custom) or args.unknown_cpu or args.unknown_gpu or args.mac:
        if not all(custom):
            parser.error("Provide --gpu, --cpu and --edit together.")
        studies = {"gpu": read(args.gpu), "cpu": read(args.cpu)}
        if shift.adapter.digest(args.edit) != studies["gpu"]["sha256"]:
            parser.error("The edit file does not match the recorded digest.")
        if args.mac:
            studies["mac"] = read(args.mac)
        follow = {
            host: read(p)
            for host, p in (("gpu", args.unknown_gpu), ("cpu", args.unknown_cpu))
            if p
        }
    else:
        studies, follow = published()
    if args.html:
        html = page(studies, follow, public=not any(custom))
        with args.html.open("x", encoding="utf-8") as f:
            f.write(html)
        print("Open", args.html)
    else:
        print(json.dumps(compare(studies, follow), indent=2))


if __name__ == "__main__":
    main()
