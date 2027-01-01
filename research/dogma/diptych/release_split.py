# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained Diptych reader and a deterministic Python archive."""

import argparse
import html
import io
import json
import zipfile

import check_split
import compare
import diptych as d
import score_split as s
import split_adapter as split
from diptych import HERE, check

NAMES = ("Original", "Attention", "Feed-forward", "Full")
QUESTIONS = (
    "Attention alone would reproduce at least three losses and at least two more than feed-forward.",
    "Feed-forward alone would retain at least ten gains and at least three more than attention.",
    "At least five of the 21 changes in correctness would need both components together.",
    "One half would pass all six preservation checks, including the fresh questions.",
)


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return stream.getvalue()


def hashes(files):
    return d.encode([{name: d.sha(b) for name, b in sorted(files.items())}])


def tr(label, *values):
    return (
        '<tr><th scope="row">'
        + label
        + "</th>"
        + "".join(f"<td>{v}</td>" for v in values)
        + "</tr>"
    )


def page(rows, report):
    old = report["original"]["arms"]
    fresh = report["fresh"]["arms"]
    total = "".join(
        tr(name, old[k]["correct"], len(old[k]["reliable"]), fresh[k]["correct"])
        for k, name in zip(d.ARMS, NAMES, strict=True)
    )
    attrib = report["original"]["attribution"]
    breakdown = "".join(
        tr(label, attrib["gain"][k], attrib["loss"][k])
        for label, k in zip(
            ("Attention only", "Feed-forward only", "Both", "Neither"),
            s.CATEGORIES,
            strict=True,
        )
    )
    predictions = "".join(
        f"<li>{q} <strong>{'Yes' if ok else 'No'}.</strong></li>"
        for q, ok in zip(QUESTIONS, report["predictions"].values(), strict=True)
    )
    data = {
        "names": NAMES,
        "meanings": d.imp.LABELS,
        "rows": [
            {
                "id": r["id"],
                "fresh": r["panel"] == "fresh",
                "codes": r["codes"],
                "prompt": r["prompt"],
                "expected": r["expected"],
                "replies": [r[a]["text"] for a in d.ARMS],
                "logits": [r[a]["logits"] for a in d.ARMS],
                "effect": r["effect"],
                "match": r["match"],
                "interaction": r["interaction"],
            }
            for r in rows
        ],
    }
    check(
        all(
            r[a]["text"] == r[a]["letter"] and r[a]["status"] == "choice"
            for r in rows
            for a in d.ARMS
        ),
        "Expand the reader for non-letter answers",
    )
    lead, finding = overview(report)
    html_text = d.read("index.html.in").decode()
    for key, value in {
        "STYLE": compare.asset("style.css").decode(),
        "TOTALS": total,
        "BREAKDOWN": breakdown,
        "PREDICTIONS": predictions,
        "LEAD": html.escape(lead),
        "FINDING": html.escape(finding),
        "CONTROLS": f"{report['matched']} of 54 controls matched the original replies, generated tokens and scores exactly.",
        "DATA": d.imp.compact(data).replace("<", "\\u003c"),
    }.items():
        marker = f"@@{key}@@"
        check(html_text.count(marker) == 1, "Bad template field " + key)
        html_text = html_text.replace(marker, value)
    check("@@" not in html_text, "Unfilled template")
    return html_text.encode()


def overview(report):
    old = report["original"]["arms"]
    lead = (
        f"We split Dissent 27B into two edits. On the original 162 prompts, the feed-forward edit "
        f"kept all {old['base']['correct']} correct answers and fixed {old['mlp']['gain']} more."
    )
    finding = (
        f"Of the 16 answers Dissent corrected, attention kept {old['attention']['kept_gains']} "
        f"and feed-forward kept {old['mlp']['kept_gains']}. "
        f"Attention also lost {old['attention']['loss']} correct answers. "
    )
    winners = [
        name for k, name in zip(d.ARMS, NAMES, strict=True) if k in report["advance"]
    ]
    finding += (
        " and ".join(winners) + " qualified for a larger test."
        if winners
        else "Neither half passed every check for a larger test."
    )
    return lead, finding


def adapters():
    path = HERE.parents[1] / "forge"
    parent = split.read(path / "q27")
    halves = split.split(parent)
    for k in d.PARTS:
        check(split.read(path / "diptych" / k) == halves[k], "Changed component " + k)
    check(split.join(halves) == parent, "Round trip")
    check(
        {k: split.hashes(v) for k, v in halves.items()}
        == json.loads(d.read("protocol.json"))["parts"],
        "Different component pins",
    )


def build():
    adapters()
    summary = check_split.verify()
    rows = d.lines(d.read("results.jsonl"))
    src = {
        k: compare.asset(k)
        for k in (
            *compare.LOCAL,
            *compare.SHARED,
            *d.job.SHARED,
            "style.css",
            "COPYING",
        )
    }
    out = {"index.html": page(rows, summary)}
    out["manifest.json"] = hashes({**src, **out})
    out["diptych.zip"] = archive({**src, **out})
    own = {
        p.name: p.read_bytes()
        for p in HERE.iterdir()
        if p.suffix in (".py", ".md", ".in", ".jsonl", ".json")
        and p.name != "checksums.json"
    }
    out["checksums.json"] = hashes({**own, **out})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in build().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            check((HERE / name).read_bytes() == value, "Rebuild " + name)
    compare.verify()
    print(
        "Diptych reproduced both 27B adapters, 180 four-way comparisons and 54 controls."
    )
