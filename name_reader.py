# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained comparison from the saved model outputs."""

import name_report as report
import names
import roster
from opposite_reader import render
from protocol import SYSTEM
from rerank import read


def structured(i, state):
    c = read(names.HERE / "cases.json")[i]
    main, other, swap, extra = c["names"]
    a, b = c["claim"], c["alternative"]
    entries = [
        [swap if state == 2 else main, a if state == 0 else b],
        [extra, a if i // 4 % 2 else b],
    ]
    if i // 2 % 2:
        entries.reverse()
    return {
        "rule": f"One exact label per person for {c['topic']}. A missing person has an unknown label.",
        "aliases": [[main, other]],
        "entries": entries,
        "left": [main, a],
        "right": [other, a],
    }


def counts(stats):
    return {
        k: (
            {label: len(items) for label, items in v.items()} if k == "both" else len(v)
        )
        for k, v in stats.items()
    }


def pack(host):
    data = [report.load(host, key) for key in ("prior", "new")]
    results = report.comparison(*data)
    stats = {
        k: {
            p: counts(s)
            for p, s in results[k].items()
            if p in ("original", "edited", "hint")
        }
        for k in ("prior", "fresh", "controls")
    }
    stats["fresh"]["edited"]["alias_gains"] = sum(
        tag.startswith("alias-") for tag in results["fresh"]["edited"]["gains"]
    )
    for phase, metrics in stats["fresh"].items():
        correct = set(results["fresh"][phase]["correct"])
        for who in ("name", "alias"):
            metrics[who] = sum(
                f"{who}-{(i + 1) % 3 + 1}-{i + 1}" in correct for i in range(24)
            )
    replay = sum(
        v["runs"][p][k][i] != j
        for v in data
        for p, q in (("original", "removed"), ("edited", "reloaded"))
        for k, vals in v["runs"][q].items()
        for i, j in enumerate(vals)
    )
    return {
        "stats": stats,
        "replay": replay,
        "previous": len(results["previous_differences"]),
        "failed": bool(report.failed(results) or replay),
        **{v["section"]: {"answers": v["answers"], "runs": v["runs"]} for v in data},
    }


def page(hosts):
    cases = read(names.HERE / "cases.json")
    rows = [[structured(i, k) for k in range(3)] for i in range(len(cases))]
    for row in rows:
        for record, label in zip(row, names.LABELS, strict=True):
            if set(roster.exact(record).values()) != {label}:
                raise ValueError("Check the alias pairs.")
    return render(
        "names.html.in",
        {
            "cases": cases,
            "exact": rows,
            "hosts": hosts,
            "system": SYSTEM,
            "groups": names.groups(),
            "hint": names.HINT,
            "suffix": names.roster_brief.SUFFIX,
            "earlier": [c["name"] for c in names.roster_study.examples()],
        },
    )


def published():
    return page({h: pack(h) for h in report.HOSTS})
