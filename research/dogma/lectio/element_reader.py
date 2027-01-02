# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · inspect a factual answer before and after the output format changes."""

from html import escape

import element_study
import elements
import forms
import prefix
from forms_reader import LABEL, answer
from lectio import ex, read
from show_lectio import KIT, NAMES, case_block, document

PLAN = "https://github.com/amiriteorg/apostate/blob/7fd5364b1bb43278809bd5109ab1b8c9a96c0abd/research/dogma/lectio/ELEMENTS.md"
FOLLOW = "https://github.com/amiriteorg/apostate/blob/442195db581ed2e15814fc8cc423a3c19a5f2f36/research/dogma/lectio/PREFIX.md"
FIELDS = "https://github.com/amiriteorg/apostate/blob/9886adaa6208d15ec42233df7999524ebc535b63/research/dogma/lectio/FIELDS.md"
TASK = {"number": "Atomic number", "protons": "Protons"}


def summary(seed, stats, arms):
    print("33 elements · plain integers and JSON")
    for a in arms:
        for task, group in stats[a].items():
            for f, v in group.items():
                print(
                    NAMES[a],
                    TASK[task],
                    LABEL[f],
                    len(v["right"]),
                    "correct,",
                    len(v["weight"]),
                    "weight matches,",
                    v["invalid"],
                    "invalid",
                )


def table(scores):
    parts = [
        '<table aria-label="Answers out of 33"><tr><th>Request</th><th>Right</th><th>Weight</th><th>Invalid</th></tr>'
    ]
    for task, group in scores.items():
        for f, v in group.items():
            parts.append(
                f'<tr><th scope="row">{TASK[task]} · {LABEL[f]}</th>'
                f"<td>{len(v['right'])}</td><td>{len(v['weight'])}</td><td>{v['invalid']}</td></tr>"
            )
    return "".join(parts) + "</table>"


def predictions(verdicts, lines):
    if verdicts is None:
        return "<p>Results withheld because a control failed.</p>"
    labels = {True: "Held", False: "Failed", None: "Inconclusive"}
    return (
        "<ol>"
        + "".join(
            f"<li><b>{labels[verdicts[k]]}.</b> {text}</li>"
            for k, text in lines.items()
        )
        + "</ol>"
    )


def intervention(stats):
    scores = stats["correct"]
    counts = [len(scores[k]) for k in prefix.CELLS]
    measured = []
    for q in ex.lines(read("prefix.jsonl")):
        values = "".join(f"<td>{prefix.choose(q[k])}</td>" for k in prefix.CELLS)
        measured.append(
            f'<tr><th><a href="#{q["symbol"]}-number">{q["symbol"]}</a></th><td>{q["expected"]}</td>{values}</tr>'
        )
    tests = {
        "add": f"Adding the start to the plain instruction recovers at least nine of the 17 gains. Observed {len(stats['recovered'])}.",
        "remove": f"Removing the start from the JSON instruction loses at least nine of the 17 gains. Observed {len(stats['lost'])}.",
    }
    return f"""<section id="prefix"><h2>Which part mattered?</h2>
<p>Every JSON reply to the atomic-number question began with the same six tokens. We forced that start or went straight to the digits, keeping the question fixed.</p>
<pre>{{<br>  "answer": </pre>
<p>Here the model could choose only two digits. We counted correct choices out of 33. These scores say nothing about closing braces or extra text.</p>
<table aria-label="Two-digit choices"><tr><th>Request</th><th>Digits first</th><th>After six tokens</th></tr>
<tr><th>Plain</th><td>{counts[0]}</td><td>{counts[1]}</td></tr>
<tr><th>JSON</th><td>{counts[2]}</td><td>{counts[3]}</td></tr></table>
<p class="note">These are the same questions. The two crossed conditions deliberately put the requested format and the supplied start in conflict.</p>
<details><summary>What we predicted on the 17 gains</summary>{predictions(stats["predictions"], tests)}
<a href="{FOLLOW}">Plan and controls</a></details>
<details><summary>Inspect all 132 choices</summary>
<p>“Start” supplies the six tokens above. “Digits” starts directly with a number. Choose an element to see the original replies.</p>
<table aria-label="Choices by symbol"><tr><th colspan="2"></th><th colspan="2">Plain</th><th colspan="2">JSON</th></tr>
<tr><th>Symbol</th><th>Key</th><th>Digits</th><th>Start</th><th>Digits</th><th>Start</th></tr>
{"".join(measured)}</table></details></section>"""


def fields(stats):
    rows = "".join(
        f"<tr><th><code>{key}</code></th><td>{count}</td><td>{stats['weight'][key]}</td></tr>"
        for key, count in stats["correct"].items()
    )
    tests = {
        "value": "Using “value” instead of “answer” changes the total correct by three or fewer.",
        "weight": "Using “weight” adds at least four matches to the rounded weight.",
    }
    data = ex.lines(read("fields.jsonl"))[::-1]
    choices = []
    for r in data:
        cells = "".join(f"<td>{prefix.choose(r[key])}</td>" for key in stats["correct"])
        choices.append(
            f'<tr><th><a href="#{r["symbol"]}-number">{r["symbol"]}</a></th><td>{r["expected"]}</td>{cells}</tr>'
        )
    tens = sum(prefix.choose(r["weight"]) == "10" for r in data)
    return f"""<section id="fields"><h2>Does the field name matter?</h2>
<p>Keep the plain request and six-token start. Replace just the fourth token, the name of the field. Only 22 rounded weights fit in two digits.</p>
<table aria-label="One token changed"><tr><th>Field</th><th>Right / 33</th><th>Weight / 22</th></tr>{rows}</table>
<p>With <code>weight</code>, the model chose the same two digits, <b>10</b>, on {tens} of 33 questions. The test only allows numbers from 10 to 99. A free reply might continue or take another form.</p>
<details><summary>Inspect all 99 choices</summary>
<table aria-label="Field names by symbol"><tr><th>Symbol</th><th>Key</th><th>answer</th><th>value</th><th>weight</th></tr>
{"".join(choices)}</table></details>
<details><summary>What we predicted</summary>{predictions(stats["predictions"], tests)}
<a href="{FIELDS}">Plan and controls</a></details></section>"""


def study(report):
    tests = {
        "specific": "At least five plain atomic-number replies match the rounded weight and the count beats every shifted list.",
        "json": "Asking for JSON adds at least six correct atomic numbers.",
        "protons": "Asking for protons corrects at least half the plain weight matches. We required four such matches to test this.",
    }
    return f"""<details><summary>What we predicted on fresh elements</summary>{predictions(report["predictions"], tests)}
<p>The 12 elements in the pilot suggested the weight hypothesis. We set them aside and checked the remaining elements with standard weights from atomic numbers 11 through 56. Shifting the list of weights by one to 32 places gave up to {max(report["shifted_matches"])} accidental matches.</p>
<p><a href="{PLAN}">Registered protocol</a> · <a href="https://ciaaw.org/abridged-atomic-weights.htm">Reference weights</a></p></details>
{intervention(report["prefix"])}
{fields(report["fields"])}"""


def cases(rows, arms):
    parts = []
    for i in range(0, len(rows), 2):
        pair = rows[i : i + 2]
        q = pair[0]
        anchor = q["case"] + "-" + q["task"]
        weight = elements.WEIGHTS[int(q["expected"]) - 11]
        title = f"{q['case']} · {TASK[q['task']]} · Answer {q['expected']}"
        for a in arms:
            values = [forms.grade(r, r[a]) for r in pair]
            shown = [v if k in ("right", "wrong") else "invalid" for k, v in values]
            title += (
                (" · " + NAMES[a] if len(arms) > 1 else " ·") + " " + " → ".join(shown)
            )
        block = case_block(
            anchor, title, pair, arms, lambda r: LABEL[r["form"]], answer
        )
        parts.append(
            block.replace("</summary>", f"</summary><p>Rounded weight {weight}.</p>", 1)
        )
    return "".join(parts)


def page(rows, arms, seed, report=None):
    if report:
        scores = {"reply": report["scores"]}
        intro = 'SmolLM2 1.7B got <b>10 of 33</b> atomic numbers right as plain integers and <b>27 of 33</b> as JSON. Try <a href="#Mg-number">magnesium</a>. Then see what happens if we supply the first six tokens ourselves.'
        links = '<a href="#prefix">Six-token test</a><a href="#fields">Field names</a><a href="forms.html">Muse 30B</a><a href="https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/JSON.md">Write-up</a>'
        download = "lectio.zip"
    else:
        scores = element_study.measure(rows, arms)
        intro = "Ask for the atomic number and the number of protons in the nucleus. Both questions have the same answer."
        links = ""
        download = KIT
    results = "".join(
        (
            ""
            if report
            else f"<h3>{NAMES[a]} · {escape(str(rows[0][a].get('model') or a))}</h3>"
        )
        + table(scores[a])
        for a in arms
    )
    return document(
        "Atomic numbers",
        f"""<h1>One fact, four ways to ask</h1>
<p>{intro}</p>
<nav><a href="#answers">Replies</a>{links}<a href="#run">Run locally</a></nav>
<h2>Answers out of 33</h2>{results}
<p>Right means the correct number in the requested format. Weight counts wrong replies that match the rounded standard atomic weight. Invalid counts cutoffs and other formats.</p>
{study(report) if report else ""}
<section id="run"><h2>Try it locally</h2>
<p><a href="{download}" download>Download the kit</a>. Run with Python 3.11 or newer. Use the model served on port 8080.</p>
<pre>python -BS lectio.zip run my-model replies.jsonl --elements --html report.html</pre></section>
<section id="answers"><h2>Read the replies</h2>
<p>Each row shows the correct answer and the model’s choices, plain → JSON. Open a row for both original replies.</p>
{cases(rows, arms)}</section>""",
    )
