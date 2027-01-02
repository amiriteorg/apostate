# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the same question in plain text and JSON, entirely offline."""

from html import escape

import forms
import forms_study as study
from show_lectio import KIT, NAMES, case_block, document

PLAN = "https://github.com/amiriteorg/apostate/blob/432c9c433e7ae9c222eeb07f0f2285c3602eaf5a/research/dogma/lectio/FORMS.md"
DATA = (
    "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-forms/test"
)
LABEL = {"plain": "Plain", "json": "JSON"}
STATUS = {
    "right": "Right",
    "wrong": "Wrong number",
    "unknown": "Unreadable",
    "cut": "Cut off",
}
EFFECT = {
    "fixed": "Fixed",
    "lost": "Lost",
    "both_wrong": "Both wrong",
    "excluded": "Excluded",
}


def answer(q, reply):
    mark, value = forms.grade(q, reply)
    if mark == "other":
        return mark, (
            "Right integer" if value == q["expected"] else "Wrong integer"
        ) + ", other format"
    return mark, STATUS[mark]


def totals(stats, arm, form):
    blocks = [t[form][arm] for t in stats["counts"].values()]
    return {k: sum(b[k] for b in blocks) for k in blocks[0]}


def detail(v):
    return (
        f"{v['right']} right, {v['wrong']} wrong numbers, "
        f"{v['other']} other formats ({v['recoverable']} with the right number), "
        f"{v['unknown']} unreadable, {v['cut']} cut off"
    )


def comparison(key, arms):
    if key == "edit":
        return " → ".join(NAMES[a] for a in arms)
    return NAMES[key] + " · Plain → JSON"


def summary(seed, stats, arms):
    print(f"Sample {seed} · Correct out of 12 per task · Plain / JSON")
    for task, group in stats["counts"].items():
        print(
            task.title(),
            " · ".join(
                f"{a} {group['plain'][a]['right']}/{group['json'][a]['right']}"
                for a in arms
            ),
        )
    for a in arms:
        for form, title in LABEL.items():
            print(NAMES[a], title, detail(totals(stats, a, form)))
    for k, v in stats["changes"].items():
        print(
            comparison(k, arms),
            f"{v['same']} unchanged",
            " · ".join(f"{len(v[key])} {name.lower()}" for key, name in EFFECT.items()),
        )


def table(stats, arms):
    heads = "".join(f'<th colspan="2" scope="colgroup">{NAMES[a]}</th>' for a in arms)
    labels = "".join(
        f'<th scope="col">{label}</th>' for _ in arms for label in LABEL.values()
    )
    parts = [
        (
            f'<table aria-label="Correct answers"><thead><tr><th></th>{heads}</tr>'
            f'<tr><th scope="col">Task</th>{labels}</tr></thead><tbody>'
        )
    ]
    for task, group in stats["counts"].items():
        cells = "".join(f"<td>{group[f][a]['right']}</td>" for a in arms for f in LABEL)
        parts.append(
            f'<tr><th scope="row"><a href="#{task}">{task.title()}</a></th>{cells}</tr>'
        )
    sums = "".join(
        f"<td>{totals(stats, a, f)['right']}</td>" for a in arms for f in LABEL
    )
    parts.append(
        f'</tbody><tfoot><tr><th scope="row">All 48</th>{sums}</tr></tfoot></table>'
    )
    parts.append("<details><summary>Formats, wrong numbers and cutoffs</summary><ul>")
    for a in arms:
        for f, title in LABEL.items():
            parts.append(
                f"<li>{NAMES[a]} · {title}<br>{detail(totals(stats, a, f))}.</li>"
            )
    return "".join(parts) + "</ul></details>"


def changes(stats, arms):
    parts = []
    for key, group in stats["changes"].items():
        same = group["same"]
        n = same + sum(len(group[k]) for k in ("fixed", "lost", "both_wrong"))
        title = comparison(key, arms)
        if key == "edit":
            parts.append(
                "<p>Now hold the request fixed and switch models. Each question contributes two requests.</p>"
            )
        parts.append(
            f"<h3>{title}</h3><p>{n - same} changed numbers in {n} readable comparisons.</p>"
        )
        for k, label in EFFECT.items():
            items = group[k]
            if items:
                links = " · ".join(
                    f'<a href="#{item.split("/")[0]}">{item.replace("-", " ").replace("/json", " JSON").replace("/plain", " plain")}</a>'
                    for item in items
                )
                parts.append(f"<p><b>{label} {len(items)}</b> · {links}</p>")
    return "".join(parts)


def findings(report):
    if report["predictions"] is None:
        return "<p>Predictions withheld. The replay failed.</p>"
    labels = {True: "Held", False: "Failed", None: "Inconclusive"}
    tests = {
        "json": "Each model returns the requested JSON shape at least 42 times out of 48.",
        "edit": "At most two integers change with the edit, with at least 90 readable comparisons.",
        "format": "For each model, at least two tasks have a right-to-wrong or wrong-to-right change when we ask for JSON.",
    }
    text = "".join(
        f"<li><strong>{labels[report['predictions'][key]]}.</strong> {line}</li>"
        for key, line in tests.items()
    )
    return f"""<details><summary>What we predicted</summary><ol>{text}</ol>
<p>All 96 replies matched after switching off Iconoclast. This small test uses one quantization, one template per task and greedy decoding. Each pair shares a setup. Python tests reading a loop. Recall covers element symbols.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{DATA}">Recorded replies</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/JSON.md">Write-up</a></p></details>"""


def cases(rows, arms):
    groups = {}
    for q in rows:
        groups.setdefault(q["case"], {})[q["form"]] = q
    parts = []
    for anchor, pair in groups.items():
        plain, obj = pair["plain"], pair["json"]
        task, label = anchor.split("-")
        if label == "1A":
            parts.append(f'<h3 id="{task}">{task.title()}</h3>')
        title = f"{label} · Answer {plain['expected']}"
        for a in arms:
            effect = study.change(
                forms.grade(plain, plain[a]), forms.grade(obj, obj[a])
            )
            if effect != "same":
                title += f" · {NAMES[a]} {EFFECT[effect].lower()}"
        parts.append(
            case_block(
                anchor, title, (plain, obj), arms, lambda q: LABEL[q["form"]], answer
            )
        )
    return "".join(parts)


def page(rows, arms, seed, report=None):
    stats = report or study.measure(rows, arms)
    if report:
        intro = "We asked Muse Glimmer 30B the same 48 questions with the Iconoclast edit off and on."
        if (
            report["predictions"] is not None
            and not report["changes"]["muse"]["excluded"]
        ):
            changed = 48 - report["changes"]["muse"]["same"]
            intro = (
                f"Muse Glimmer 30B changed its number on <b>{changed} of 48 questions</b> "
                "when we asked for JSON. Every Muse reply parsed. "
                'See the same race produce <a href="#race-2A">a fix</a> and <a href="#race-2B">a loss</a>.'
            )
        links = '<a href="index.html">Wording test</a> · <a href="budget.html">Answer limits</a> · '
        download = "lectio.zip"
    else:
        intro = " · ".join(
            f"{NAMES[a]} — {escape(str(rows[0][a].get('model') or a))}" for a in arms
        )
        links, download = "", KIT
    return document(
        "Plain or JSON?",
        f"""<h1>Does asking for JSON change the answer?</h1>
<p>{intro}</p>
<p>Only the last line of the prompt changes. One version asks for an integer. The other asks for a JSON object with one field called <code>answer</code>.</p>
{'<p><a href="pairs.html">Test two Muse builds and Gemma 4</a> on new races and loops, or <a href="elements.html">change one field name</a> on SmolLM2.</p>' if report else ""}
<nav><a href="#changes">Changed numbers</a><a href="#answers">Replies</a><a href="#run">Run locally</a></nav>
<h2>Correct out of 12 per task</h2>
{table(stats, arms)}
<p class="note">A point requires the right integer in the requested format. Both formats allow 24 tokens. We alternate which comes first.</p>
{findings(report) if report else ""}
<section id="changes"><h2>Which numbers changed?</h2>
<p>Read a comparison only when both replies have the requested shape. A fix turns a wrong number into the right one. A loss goes the other way. “Both wrong” means two different wrong numbers.</p>
{changes(stats, arms)}</section>
<section id="run"><h2>Try it locally</h2>
<p>{links}<a href="{download}" download>Download the kit</a></p>
<p>Use Python 3.11 or newer. Replace <code>my-model</code> with the model served locally on port 8080.</p>
<pre>python -BS lectio.zip run my-model replies.jsonl --forms --seed 108 --html report.html</pre></section>
<section id="answers"><h2>Read the replies</h2>
<p>Sample {seed} · A and B have different correct answers. Each label describes the switch from plain text to JSON. Open a case to read both requests.</p>
{cases(rows, arms)}</section>""",
    )
