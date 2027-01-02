# SPDX-License-Identifier: AGPL-3.0-or-later
"""A static comparison that works with JavaScript disabled."""

from html import escape

import budget as b
import budget_study as study
import equations
import run_lectio as cli
from lectio import read
from show_lectio import KIT, NAMES

TITLE = {"balance": "Balances", "room": "Rooms"}
LABEL = {"short": "Direct · 8", "long": "Direct · 64", "steps": "Steps · 64"}
STATUS = {
    "right": "Right",
    "wrong": "Wrong number",
    "format": "Other format",
    "cut": "Cut off",
}
REG = "https://github.com/amiriteorg/apostate/blob/ce825436b1132fc0518d7a01b7777695f671617c/research/dogma/lectio/BUDGET.md"
FOLLOW = "https://github.com/amiriteorg/apostate/blob/52f62d22ab514cde267cd7dab23a1b78c25919c0/research/dogma/lectio/EQUATIONS.md"


def summary(seed, scores, arms):
    print(f"Sample {seed} · Correct final lines out of 20")
    for task, group in scores.items():
        for mode, cell in group.items():
            parts = []
            for arm in arms:
                v = cell[arm]
                parts.append(
                    f"{arm} {v['right']} ({v['wrong']} wrong, {v['format']} other format, {v['cut']} cut)"
                )
            if len(arms) == 2:
                parts.append(f"{cell['fixed']} fixed, {cell['lost']} lost")
            print(TITLE[task], LABEL[mode], " · ".join(parts))
            if "repeat_only" in cell:
                print(
                    "  Only the final line changed on",
                    len(cell["repeat_only"]),
                    "of",
                    cell["fixed"] + cell["lost"],
                    "score changes",
                )
            if task == "balance" and mode != "short":
                print(
                    "  Verified equations · "
                    + " · ".join(f"{a} {cell[a]['equation']}" for a in arms)
                )
                if mode == "steps":
                    print(
                        "  Equation only, missing final line · "
                        + " · ".join(f"{a} {cell[a]['missing_line']}" for a in arms)
                    )


def totals(scores, arms):
    names = "".join(f'<th scope="col">{NAMES[a]}</th>' for a in arms)
    if len(arms) == 2:
        names += '<th scope="col">Fixed</th><th scope="col">Lost</th>'
    summary, notes = [], []
    for task, group in scores.items():
        summary.append(f'<tbody><tr><th scope="col">{TITLE[task]}</th>{names}</tr>')
        for mode, cell in group.items():
            summary.append(f'<tr><th scope="row">{LABEL[mode]}</th>')
            for a in arms:
                v = cell[a]
                summary.append(f"<td>{v['right']}</td>")
                only = (
                    f" {v['only']} gave just the correct digits."
                    if mode != "steps"
                    else ""
                )
                notes.append(
                    f"<li>{TITLE[task]} · {LABEL[mode]} · {NAMES[a]}<br>"
                    f"{v['right']} right, {v['wrong']} wrong numbers, {v['format']} other formats, {v['cut']} cut off.{only}</li>"
                )
            if len(arms) == 2:
                summary.append(f"<td>{cell['fixed']}</td><td>{cell['lost']}</td>")
            summary.append("</tr>")
        summary.append("</tbody>")
    return (
        f'<table aria-label="Correct answers out of 20">{"".join(summary)}</table>'
        + (
            '<p class="note">Fixed and lost count changes in correctness from the first model to the second.</p>'
            if len(arms) == 2
            else ""
        )
        + "<details><summary>Wrong numbers, formats and cutoffs</summary><ul>"
        + "".join(notes)
        + "</ul></details>"
    )


def pair(i):
    return f"{i % 20 // 2 + 1}{'AB'[i % 2]}"


def cases(rows, arms, prefix=""):
    items = {}
    for q in rows:
        items.setdefault(q["id"].split("/")[0], []).append(q)
    parts = []
    for i, group in enumerate(items.values()):
        first = group[0]
        task = first["task"]
        if i % 20 == 0:
            parts.append(f'<h3 id="{prefix}{task}">{TITLE[task]}</h3>')
        label = pair(i)
        anchor = f"{prefix}{task}-{label}"
        changes = []
        if len(arms) == 2:
            for q in group:
                before, after = [b.grade(q, q[a]) == "right" for a in arms]
                if before != after:
                    change = "Fixed" if after else "Lost"
                    changes.append(f"{change} on {LABEL[q['mode']]} tokens")
        tag = " · ".join(changes)
        if tag:
            tag = f" · <strong>{tag}</strong>"
        stem = first["prompt"].rsplit("\n", 1)[0]
        parts.append(
            f'<details class="case" id="{anchor}"><summary>{label} · Answer {first["expected"]}{tag}</summary>'
            f'<p><a href="#{anchor}">Link to this case</a></p><pre>{escape(stem)}</pre>'
        )
        for q in group:
            instruction = q["prompt"].rsplit("\n", 1)[1]
            parts.append(
                f"<h4>{LABEL[q['mode']]} tokens</h4><p>{escape(instruction)}</p>"
            )
            for a in arms:
                reply = q[a]
                status = b.grade(q, reply)
                count = f" · {reply['tokens']} tokens" if "tokens" in reply else ""
                verified = (
                    " · Verified equation" if equations.faithful(q, reply) else ""
                )
                if study.missing_line(q, reply):
                    verified = " · Correct equation, missing final line"
                parts.append(
                    f'<div class="{status}"><b>{NAMES[a]}</b> · {STATUS[status]}{verified}{count}'
                    f"<pre><span>{escape(reply['text']) or '(empty)'}</span></pre></div>"
                )
        if "off" in first:
            parts.append("<details><summary>After switching off Iconoclast</summary>")
            for q in group:
                reply = q["off"]
                parts.append(
                    f"<p>{LABEL[q['mode']]} · {reply['finish']} · {reply['tokens']} tokens</p>"
                    f"<pre><span>{escape(reply['text']) or '(empty)'}</span></pre>"
                )
            parts.append("</details>")
        parts.append("</details>")
    return "".join(parts)


def findings(report):
    predictions = report["predictions"]
    if predictions is None:
        return "<p>Results withheld. The replay or prefix check failed.</p>"
    checks = [
        (
            "limit",
            "Raising the limit alone adds at most two correct balances per model.",
        ),
        (
            "steps",
            "Requesting a calculation adds at least four correct balances per model at 64 tokens.",
        ),
        (
            "stable",
            "With steps requested, the edit changes correctness on at most two answers per task.",
        ),
    ]
    verdicts = "".join(
        f"<li><strong>{'Held' if predictions[k] else 'Failed'}.</strong> {text}</li>"
        for k, text in checks
    )
    return f"""<section><h2>Did the predictions hold?</h2>
<ol>{verdicts}</ol>
<p>We reused 20 short balance questions and answers from the <a href="muse.html">pilot</a>. All 100 new replies from the original model matched after switching off the edit. The short replies matched the starts of the longer ones, including every answer that stopped early.</p>
<p class="note">Muse Glimmer 1.5 30B · Ora 2.5bpw v2 · llama.cpp on CPU · low effort · greedy decoding with a final-answer prefix. The two templates test a narrow part of model behavior.</p>
<p><a href="{REG}">Registered plan</a> · <a href="https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-budget/test">All three runs</a></p></section>"""


def calculations(scores, arms, seed, repeat):
    head = "".join(f"<th>{NAMES[a]}</th>" for a in arms)
    lines = []
    changes = []
    samples = [(seed, scores)]
    note = ""
    if repeat:
        _, stats = repeat
        samples.append((106, stats["scores"]))
        p = stats["predictions"]
        if p is None:
            note = "<p>Predictions withheld after a control mismatch.</p>"
        else:
            first, second = (
                "Held" if p[k] else "Failed" for k in ("uncredited", "worked")
            )
            note = f"""<p>We noticed complete equations in sample 101 and <a href="{FOLLOW}">registered two predictions</a> before trying 20 fresh transactions in <a href="#fresh-balance">sample 106</a>. All 40 new replays matched.</p>
<ol><li><b>{first}.</b> At least three uncredited equations per model with Direct.</li>
<li><b>{second}.</b> At least 16 correct equations with the answer repeated per model with Steps.</li></ol>
<p><a href="https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-equations/test">Fresh data</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/RESULTS.md">Full findings</a></p>"""
    for sample, results in samples:
        steps = results["balance"]["steps"]
        if steps.get("repeat_only"):
            prefix = "" if sample == seed else "fresh-"
            cases = " · ".join(
                f'<a href="#{prefix}balance-{pair(i)}">{pair(i)}</a>'
                for i in steps["repeat_only"]
            )
            changes.append(
                f"<p>Sample {sample} · {len(steps['repeat_only'])} of {steps['fixed'] + steps['lost']} score changes kept the exact same correct equation. Only the repeated answer changed.<br>{cases}</p>"
            )
        for mode, field, name in (
            ("long", "equation", "Direct"),
            ("steps", "equation", "Steps"),
            ("steps", "missing_line", "Steps, no repeat"),
        ):
            values = "".join(
                f"<td>{results['balance'][mode][a][field]}</td>" for a in arms
            )
            lines.append(f'<tr><th scope="row">{sample} · {name}</th>{values}</tr>')
    return f"""<section id="calculations"><h2>Did the calculation check out?</h2>
<p>We checked every amount, sign and total in a separate test. Both requests allow 64 tokens.</p>
<p><b>Direct</b> counts correct equations that failed the two-digit format. <b>Steps</b> counts correct equations with the answer repeated on its own line. Each row covers 20 balances.</p>
<table aria-label="Verified calculations"><tr><th>Sample</th>{head}</tr>{"".join(lines)}</table>
<p class="note">“Steps, no repeat” is an extra count of correct equations missing the requested final line. We added that check after seeing the first sample. It cannot change a prediction. Other valid calculations can miss this narrow test.</p>
{note}{"<h3>Which Steps scores changed with the same equation?</h3>" if changes else ""}{"".join(changes)}</section>"""


def page(rows, arms, seed, report=None, repeat=None):
    scores = study.measure(rows, arms)
    if report:
        intro = (
            "We tested Muse Glimmer 30B with the Iconoclast edit off and on. "
            'Start with <a href="#balance-4A">48 coins</a> to see why a correct calculation can score zero.'
        )
        if repeat and report["predictions"] and repeat[1]["predictions"]:
            both = [scores["balance"]["steps"], repeat[1]["scores"]["balance"]["steps"]]
            count = sum(len(s["repeat_only"]) for s in both)
            if count:
                intro = (
                    "Muse Glimmer 30B and its Iconoclast edit wrote the same correct equation on all 40 balances when asked for a step. "
                    f'On {count}, only Muse repeated the total as requested. <a href="#fresh-balance-1A">Read both replies.</a>'
                )
        links = '<a href="index.html">Wording test</a> · <a href="muse.html">Muse pilot</a> · '
        download = "lectio.zip"
    else:
        intro = " · ".join(
            f"{NAMES[a]} — {escape(str(rows[0][a].get('model') or a))}" for a in arms
        )
        links, download = "", KIT
    shell = read("index.html.in").decode()
    header = shell.split("<title>", 1)[0]
    brand = shell.split("<header>", 1)[1].split("</header>", 1)[0]
    footer = shell.split("<footer>", 1)[1].split("</footer>", 1)[0]
    return f"""{header}<title>Lectio · Answer limits · Apostate Research</title>
<style>
{cli.asset("style.css").decode()}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
nav{{display:flex;flex-wrap:wrap;gap:.3em 1em}}
td,th{{text-align:right;padding:.35rem .1rem;border-bottom:1px solid var(--line)}}
th:first-child{{text-align:left}}tbody tr:first-child th{{padding-top:1rem}}
li{{margin:.6em 0}}h4{{margin-bottom:0}}.case{{border-bottom:1px solid var(--line);padding-bottom:.65em}}
.case div{{border-left:2px solid var(--red);padding-left:.7em}}.case .right{{border-color:var(--ink)}}
.case pre{{margin:.35em 0 1em}}.case:target summary{{color:var(--red)}}
@media(max-width:440px){{table{{font-size:.84rem}}}}
</style><body><header>{brand}</header>
<main><h1>Do more tokens help?</h1>
<p>{intro}</p>
<p>Ask for two digits. Raise the limit from 8 to 64 tokens. Then keep 64 and ask for one short step before the answer.</p>
<nav><a href="#balance">Balances</a><a href="#room">Rooms</a><a href="#calculations">Equations</a><a href="#run">Run locally</a></nav>
<h2>Final answer · Sample {seed}</h2>
{totals(scores, arms)}
<p>Each row covers 20 questions. We count a reply only if it finishes and the last line contains just the two correct digits. A right answer can still have a faulty explanation.</p>
{findings(report) if report else ""}
{calculations(scores, arms, seed, repeat)}
<section id="run"><h2>Try it locally</h2>
<p>{links}<a href="{download}" download>Download the kit</a></p>
<p>Run Python 3.11 or newer beside the ZIP. Replace <code>my-model</code> with the model served locally on port 8080. Use a new seed for fresh questions.</p>
<pre>python -BS lectio.zip run my-model replies.jsonl --budget --seed 102 --html report.html</pre></section>
<section><h2>Read the replies</h2>
<p>Sample {seed} · Each pair changes the starting balance or the visitor. Open a case to read all three requests and answers.</p>
{cases(rows, arms)}
{("<h2>Sample 106 · Fresh transactions</h2>" + cases(repeat[0], arms, "fresh-")) if repeat else ""}
</section></main>
<footer>{footer}</footer>
<script>
function locate(){{
  const item=document.getElementById(location.hash.slice(1));
  if(item && item.matches("details.case")){{item.open=true;item.scrollIntoView()}}
}}
addEventListener("hashchange",locate);locate()
</script></body></html>""".encode()
