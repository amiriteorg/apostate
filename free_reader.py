"""Show the four conditions for each saved Apostate Dissent prompt offline."""

import json

from opposite_reader import render
from research.free import check, evidence, years


def published():
    cases, main = check.load()
    questions, direct = years.load()
    supplied = evidence.load()
    selected = evidence.select(supplied["cosine"])
    prompts = evidence.prompts(supplied["cosine"])
    sources = json.loads((check.HERE / "years.json").read_bytes())
    views = {k: [] for k in ("catalog", "history", "source", "missing")}

    def add(view, kind, prompt, key, report, i, guide="", url="", note=""):
        outputs = {k: replies[i] for k, replies in report["runs"].items()}
        views[view].append(
            {
                "kind": kind,
                "prompt": prompt,
                "key": key,
                "outputs": outputs,
                "guide": guide,
                "url": url,
                "note": note,
            }
        )

    for i, (kind, q, key) in enumerate(cases):
        add("catalog", kind, q, key, main, i, check.GUIDE)
    for i, (lang, q, year, url, guide) in enumerate(questions):
        add("history", lang, q, year, direct, i, guide, url)
        for view, j in (("source", i), ("missing", i + 24)):
            key = year if view == "source" else "UNKNOWN"
            add(
                view,
                lang,
                prompts[j],
                key,
                supplied,
                j,
                url=url,
                note=sources[selected[j]][1],
            )
    return render("free.html.in", views)
