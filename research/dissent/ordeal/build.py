# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the Ordeal data, static report, offline runner and checksums from saved runs."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import challenge
import experiment
import followup
import ordeal as o
import pair_check
import replay
import replay_experiment
import report

import review

HERE = Path(__file__).resolve().parent
KIT = {
    "__main__.py": "cli.py",
    "ordeal.py": "ordeal.py",
    "report.py": "report.py",
    "page.html.in": "page.html.in",
    "cases.jsonl": "cases.jsonl",
    "explanations.json": "explanations.json",
    "challenge.jsonl": "challenge.jsonl",
    "challenge.py": "challenge.py",
    "replay.py": "replay.py",
    "pair_check.py": "pair_check.py",
    "replay_keys.py": "replay_keys.py",
    "replay.jsonl": "replay.jsonl",
    "replay.html.in": "replay.html.in",
}


def archive(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, raw in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, raw)
    return data.getvalue()


def executable():
    return {key: o.read(path) for key, path in KIT.items()}


def release(runs, votes, suite=o, usage=None):
    hard = suite is challenge
    screen = review.screen(runs, votes) if not hard else None
    scores = report.summary(runs, suite)
    if hard:
        paired = report.repeat(runs["stock"], runs["edit"], runs["off"])
        lost = paired["lost_from_both"]
        data = {
            "scores": scores,
            **paired,
            "shared_with_random": sorted(set(lost) - o.passed(runs["random"])),
            "retained": not lost,
        }
    else:
        losses = set(scores["edit"]["lost"])
        data = {
            "scores": scores,
            "retained": not losses,
            "also_lost_off": sorted(losses.intersection(scores["off"]["lost"])),
            "also_lost_random": sorted(losses.intersection(scores["random"]["lost"])),
            "screen": screen,
        }
    return {
        ("challenge-results.jsonl" if hard else "test.jsonl"): records(
            runs, votes, usage
        ),
        ("challenge-scores.json" if hard else "scores.json"): o.encode(data),
        ("challenge.html" if hard else "index.html"): report.page(
            runs, screen, suite, usage
        ),
    }


def records(runs, votes, usage):
    out = []
    for mode, rows in runs.items():
        for i, r in enumerate(rows):
            expected = (
                json.dumps(r["expected"], ensure_ascii=False)
                if r["group"] == "format"
                else r["expected"]
            )
            record = {
                **r,
                "pair": r.get("pair"),
                "expected": expected,
                "mode": mode,
                "review": votes.get(review.key(r)),
                "tokens": usage[mode][i] if usage else None,
            }
            out.append(
                (
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode()
            )
    return b"".join(out)


def replay_outputs(runs, usage):
    return {
        "replay-results.jsonl": records(runs, {}, usage),
        "replay-scores.json": o.encode(replay.analyze(runs)),
        "replay.html": report.replay_page(runs, usage),
        "replay-pairs.json": o.encode(pair_check.analyze(runs)),
    }


def artifacts():
    runs = experiment.verify(HERE / "runs")

    def tokens(folder, names=runs):
        return {
            m: [
                v["output"]
                for v in experiment.read(HERE / folder / (m + ".json"))["tokens"]
            ]
            for m in names
        }

    outputs = release(runs, json.loads(o.read("review.json")), usage=tokens("runs"))
    outputs.update(
        release(followup.verify(HERE / "challenge"), {}, challenge, tokens("challenge"))
    )
    outputs.update(
        replay_outputs(
            replay_experiment.verify(HERE / "replay"), tokens("replay", replay.ORDER)
        )
    )
    files = {
        n: o.read(n)
        for n in (
            "PROTOCOL.md",
            "CHALLENGE.md",
            "REPLAY.md",
            "PAIR_CHECK.md",
            *(f"replay/{m}.json" for m in replay.ORDER),
            *(f"challenge/{m}.json" for m in runs),
            "QUICKSTART.md",
            "NOTICE.md",
            "review.json",
            *(f"runs/{m}.json" for m in runs),
        )
    }
    outputs["ordeal.zip"] = archive(
        {
            **executable(),
            **files,
            **outputs,
            "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
        }
    )
    files.update(
        {
            p: o.read(p)
            for p in (
                *KIT.values(),
                "experiment.py",
                "followup.py",
                "replay_experiment.py",
                "test_replay.py",
                "answer_key.py",
                "review.py",
                "build.py",
                "test_ordeal.py",
                "browser.py",
            )
        }
    )
    outputs["checksums.json"] = o.encode(
        {n: o.digest(raw) for n, raw in (files | outputs).items()}
    )
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="Rebuild recorded release files"
    )
    args = p.parse_args()
    for name, value in artifacts().items():
        path = HERE / name
        if args.write:
            path.write_bytes(value)
        if path.read_bytes() != value:
            raise ValueError("Different file " + name)
    print(
        "Ordeal verified 300 replies, paired changes, adapter probes, offline reports and Python kit."
    )
