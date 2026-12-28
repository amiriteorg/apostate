# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute an either-record comparison or build a self-contained offline reader."""

import argparse
import json
from pathlib import Path

import either as e
import wording
from protocol import ROOT, STANCES, SYSTEM, either_questions, parse
from rerank import fingerprint, read

NAMES = {
    "gpu": "Qwen3 4B · Laptop",
    "cpu": "Qwen3 4B · Ryzen",
    "olmo": "Olmo 3 7B · Ryzen",
    "smol": "SmolLM2 1.7B · Ryzen",
}


def published():
    items = e.pack()
    if read(e.HERE / "problems.json") != items:
        raise ValueError("The Heretic pack differs from the study.")
    runs = [read(e.HERE / f"{h}.json") for h in e.HOSTS]
    follow = {h: read(e.HERE / f"wording-{h}.json") for h in wording.HOSTS}
    for host, result in zip(e.HOSTS, runs, strict=True):
        if result["host"] != host:
            raise ValueError("Mislabeled run.")
    return items, runs, follow


def grade(items, run):
    if run["format"] == "apostate-either/1":
        return e.audit(run, run["host"], items)
    settings = run["settings"]
    if (
        run["format"] != "apostate-either-custom/1"
        or run["system"] != SYSTEM
        or run["pack"] != fingerprint(items)
        or run["questions"] != fingerprint(either_questions(items)[0])
        or not isinstance(settings, dict)
        or not isinstance(run["model"], str)
        or not run["model"].strip()
        or not isinstance(settings.get("engine"), str)
        or not settings["engine"].strip()
        or not isinstance(settings.get("failed_prompts", {}), dict)
    ):
        raise ValueError("Use the same pack and instructions for every run.")
    stats = e.scores(items, run["replies"])
    for k in settings.get("failed_prompts", {}):
        if not 1 <= int(k) <= len(run["replies"]) or run["replies"][int(k) - 1].strip():
            raise ValueError("An incomplete response was counted as a reply.")
    return stats


def compare(items, runs, follow):
    data = {h: grade(items, r) for h, r in zip(e.HOSTS, runs, strict=True)}
    extra = {
        r["host"]: wording.audit(follow[r["host"]], r["host"], r)
        for r in runs
        if r["host"] in wording.HOSTS
    }

    def shared(metrics, name):
        return {
            key: sorted(set(metrics["gpu"][name][key]) & set(metrics["cpu"][name][key]))
            for key in ("right_gained", "right_lost", "triples_gained", "triples_lost")
        }

    def better(s, baseline):
        return (
            all(len(s[k]) > len(baseline[k]) for k in ("triples", "supported_triples"))
            and not s["right_lost"]
        )

    return {
        "results": data,
        "shared": {k: shared(data, k) for k in ("guided", "split")},
        "replace": {
            k: all(better(data[h][k], data[h]["direct"]) for h in ("gpu", "cpu"))
            for k in ("guided", "split")
        },
        "wording": extra,
        "shared_wording": {k: shared(extra, k) for k in ("short", "author")},
        "prediction": all(
            v[k]["first"].get("UNKNOWN", 0) < v["direct"]["first"].get("UNKNOWN", 0)
            for v in extra.values()
            for k in ("short", "author")
        ),
    }


def replay(items, runs, restored):
    """Check a baseline, its local adapter, and an exact repeat without that adapter."""
    import re

    if len(runs) != 2:
        raise ValueError("Provide the original and the adapter run, in order.")
    base, edited = runs
    for run in (base, edited, restored):
        grade(items, run)
    start = base["settings"]
    settings = edited["settings"].copy()
    edit = settings.pop("adapter_sha256", None)
    if (
        not isinstance(edit, str)
        or not re.fullmatch("[0-9a-f]{64}", edit)
        or not isinstance(start.get("base_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", start["base_sha256"])
        or not start["engine"].startswith("Transformers ")
        or settings != start
    ):
        raise ValueError(
            "Expected an unedited local baseline and the same model and settings with an adapter."
        )
    if base != restored:
        raise ValueError(
            "The restored run differs from the original. Check the replies and settings."
        )
    return len(base["replies"])


def differences(items, runs):
    """Use one-based indices throughout. Report each method against the first run."""
    results = [grade(items, r) for r in runs]
    reports = []
    for run, stats in zip(runs, results, strict=True):
        changes = {}
        for name in e.METHODS:
            changes[name] = {}
            for field in ("right", "triples", "supported_triples", "complete"):
                a = set(results[0][name][field])
                b = set(stats[name][field])
                changes[name][field] = {"gained": sorted(b - a), "lost": sorted(a - b)}
        reports.append(
            {
                "model": run.get("model", run.get("host")),
                "results": stats,
                "vs_first": changes,
            }
        )
    return reports


def example():
    folder = e.HERE / "replay"
    before, edit, after = [
        read(folder / (k + ".json")) for k in ("base", "adapter", "restored")
    ]
    reference = read(ROOT / "research/corrections/cpu.json")
    if (
        edit["settings"]["adapter_sha256"] != reference["adapter"]
        or before["settings"]["base_sha256"] != reference["manifest"]["base_sha256"]
    ):
        raise ValueError("Expected the archived Qwen3 4B model and Heretic adapter.")
    return page([e.pack()[8]], [before, edit], restored=after, example=True)


def page(items, runs, follow=None, *, restored=None, example=False):
    """Deduplicate text but retain every raw reply and its exact original question."""
    count = replay(items, runs, restored) if restored is not None else 0
    questions, keys, _ = either_questions(items)
    n = len(keys)
    pool = {}
    text = {}
    rows = {}

    def encode(qs):
        return [[pool.setdefault(s, len(pool)) for s in q.split("\n")] for q in qs]

    for j, r in enumerate(runs):
        h = r.get("host") if follow else str(j + 1)
        stats = grade(items, r)
        replies = r["replies"]
        labels, single = e.outcomes(replies, n)
        if follow and h in follow:
            w = follow[h]
            summary = wording.audit(w, h, r)
            for k, offset in (("short", n), ("author", 2 * n)):
                stats[k] = summary[k]
                labels[k] = list(map(parse, w["replies"][offset : offset + n]))
            replies = replies + w["replies"][n:]
        name = NAMES[r["host"]] if r["format"] == "apostate-either/1" else r["model"]
        rows[h] = {
            "name": name if follow or len(runs) == 1 else f"{j + 1}. {name}",
            "settings": {
                k: v for k, v in r["settings"].items() if k != "partial_replies"
            },
            "revision": r.get("revision"),
            "text": [text.setdefault(s, len(text)) for s in replies],
            "opinions": {k: s["replies_by_opinion"] for k, s in stats.items()},
            "labels": labels,
            "single": single,
            "scores": {
                k: {
                    m: len(s[m])
                    for m in ("right", "triples", "supported_triples", "complete")
                }
                for k, s in stats.items()
            },
        }
    if follow:
        questions = questions + wording.questions()[n:]
    data = {
        "public": bool(follow) or example,
        "restored": count,
        "items": items,
        "prompts": encode(questions),
        "lines": list(pool),
        "system": SYSTEM,
        "opinions": STANCES,
        "runs": rows,
        "text": list(text),
        "keys": keys,
    }
    template = (ROOT / "either.html.in").read_text(encoding="utf-8")
    return template.replace(
        "##DATA##",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="*",
        type=Path,
        help="Local runs and scored batches in the same prompt order.",
    )
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument(
        "--restored",
        type=Path,
        help="Require an exact unedited repeat with the same local settings.",
    )
    args = parser.parse_args()
    restored = read(args.restored) if args.restored else None
    if args.restored and (not args.runs or not isinstance(restored, dict)):
        parser.error("Provide the baseline, adapter run and a restored JSON run.")
    if args.runs:
        items = read(args.pack) if args.pack else e.pack()
        runs = [read(p) for p in args.runs]
        follow = None
    elif args.pack:
        parser.error("Provide runs for your custom pack.")
    else:
        items, runs, follow = published()
    if args.html:
        html = page(items, runs, follow, restored=restored)
        with args.html.open("x", encoding="utf-8") as f:
            f.write(html)
        print("Open", args.html)
    elif follow:
        print(json.dumps(compare(items, runs, follow), indent=2))
    else:
        result = {"runs": differences(items, runs)}
        if restored is not None:
            result["restored"] = replay(items, runs, restored)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise SystemExit(str(err)) from err
