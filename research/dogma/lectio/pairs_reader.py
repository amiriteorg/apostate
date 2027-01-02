# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read A and B together, including the complete replies behind every number."""

import re
from html import escape

import bare
import forms
import pairs_study as study
from forms_reader import LABEL, answer
from lectio import check
from show_lectio import KIT, NAMES, document

PLAN = "https://github.com/amiriteorg/apostate/blob/f012ce1e628af58ea5eb0dff846271600f56c53c/research/dogma/lectio/PAIRS.md"
DATA = (
    "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-pairs/test"
)
STUDY = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/BOTH.md"
TASK = {"all": "Both tasks", "race": "Race order", "python": "Python loops"}


def ratio(k, n):
    return f"{k}/{n}" if n else "—"


def summary(seed, stats, arms):
    print(f"Sample {seed} · Paired questions")
    for task, title in TASK.items():
        block = stats[task]
        n = block["pairs"]
        print(title)
        for arm in arms:
            for f, v in block["scores"][arm].items():
                print(
                    f"  {NAMES[arm]} {LABEL[f]} · {v['right']}/{2 * n} right · "
                    f"{v['solved']}/{n} pairs solved · {ratio(v['same'], v['valid_pairs'])} repeated · "
                    f"{2 * n - v['valid']} invalid"
                )
    if len(arms) >= 2:
        c = stats["all"]["cross"]
        print(
            NAMES[arms[0]],
            "and",
            NAMES[arms[1]],
            "·",
            c["eligible"],
            "eligible questions · changed integers out of",
            c["eligible"] * 2,
            "· format",
            c["format"],
            "· model",
            c["model"],
        )
    print(
        "Both questions right in both formats ·",
        " · ".join(
            f"{NAMES[arm]} {len(ids)}/24"
            for arm, ids in stats["all"]["consistent"].items()
        ),
    )


def table(block):
    rows = []
    n = block["pairs"]
    for arm, scores in block["scores"].items():
        for f, v in scores.items():
            rows.append(
                f'<tr><th scope="row">{NAMES[arm]} · {LABEL[f]}</th>'
                f"<td>{v['right']}/{2 * n}</td><td>{v['solved']}/{n}</td>"
                f"<td>{ratio(v['same'], v['valid_pairs'])}</td><td>{2 * n - v['valid']}</td></tr>"
            )
    return (
        "<table><thead><tr><th>Run</th><th>Right</th><th>Pairs</th>"
        "<th>Same</th><th>Invalid</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def links(cases):
    return (
        " ".join(f'<a href="#{key.rstrip("AB")}">{key}</a>' for key in cases) or "None"
    )


def changed(stats, arms):
    solved = stats["all"]["consistent"]
    counts = " · ".join(f"{NAMES[a]} {len(ids)}/24" for a, ids in solved.items())
    parts = [
        f"<details><summary>Right in both formats · {counts}</summary>",
        "<p>Both questions must pass in plain text and JSON. This extra check needs four correct replies per scenario.</p>",
        *(f"<p><b>{NAMES[a]}</b> · {links(ids)}</p>" for a, ids in solved.items()),
        "</details>",
    ]
    if len(arms) >= 2:
        cross = stats["all"]["cross"]
        n = cross["eligible"]
        parts.append(f"""<section id="cross"><h2>Which switch changed the number?</h2>
<p>Compare {NAMES[arms[0]]} with {NAMES[arms[1]]}. On {n} of 48 questions all four replies had the requested shape. Each such question gives two comparisons per row.</p>
<table><thead><tr><th>Switch</th><th>Changed</th><th>Fixed</th><th>Lost</th><th>Both wrong</th></tr></thead><tbody>""")
        for key in ("format", "model"):
            v = cross["directions"][key]
            parts.append(
                f'<tr><th scope="row">{key.title()}</th><td>{ratio(cross[key], 2 * n)}</td>'
                f"<td>{v['fixed']}</td><td>{v['lost']}</td><td>{v['both_wrong']}</td></tr>"
            )
        parts.append(
            f'</tbody></table><p class="note">Read from plain to JSON, or from {NAMES[arms[0]]} to {NAMES[arms[1]]}. '
            "“Both wrong” counts two different wrong integers. A question can change under both switches.</p>"
            "<details><summary>Find questions by what changed</summary>"
        )
        for name, items in cross["cases"].items():
            parts.append(f"<p>{name.title()} · {len(items)}<br>{links(items)}</p>")
        parts.append("</details></section>")
    parts.append(
        "<details><summary>See where points moved and formats failed</summary>"
    )
    for arm, diff in stats["all"]["changes"].items():
        parts.append(f"<h3>{NAMES[arm]} · Plain to JSON</h3>")
        for label, key in (
            ("Fixes", "fixed"),
            ("Losses", "lost"),
            ("Swapped sides", "swapped"),
            ("Invalid in either format", "excluded"),
        ):
            parts.append(f"<p>{label} · {len(diff[key])}<br>{links(diff[key])}</p>")
        for f, v in stats["all"]["scores"][arm].items():
            if v["valid"] != 48:
                parts.append(
                    f"<p>{LABEL[f]} · Of {48 - v['valid']} invalid replies, {v['recoverable']} contained the right number in another recognized format.</p>"
                )
    parts.append("</details>")
    return "".join(parts)


def working(q):
    """Derive the key from the generated question without executing a program."""
    prompt = q["prompt"]
    if q["task"] == "settings":
        name = re.search(r"active in (Cedar|Maple)\?", prompt)[1]
        entries = re.findall(rf"Owner sets {name} to (\d+)\.", prompt)
        check(entries[-1] == q["expected"], "Check settings key")
        return f"Owner limits for {name} in order · " + " → ".join(entries)
    if q["task"] == "race":
        after = dict(re.findall(r"(\d+) beat (\d+)\.", prompt))
        (first,) = after.keys() - set(after.values())
        order = [first]
        for _ in range(4):
            order.append(after[order[-1]])
        position = 1 if "second?" in prompt else 3
        check(order[position] == q["expected"], "Check race key")
        label = "Second" if position == 1 else "Fourth"
        return " → ".join(order) + f". {label} is {order[position]}."
    values = re.findall(r"\d+", prompt.splitlines()[1])
    start = int(re.search(r"range\(([01]), 6, 2\)", prompt)[1])
    selected = values[start::2]
    check(str(sum(map(int, selected))) == q["expected"], "Check loop key")
    return " + ".join(selected) + " = " + q["expected"]


def recorded(group, arms, extra):
    parts = []
    for pair, members in group.items():
        a, b = [m["plain"]["expected"] for m in members.values()]
        title = pair.replace("-", " ").title()
        parts.append(f"""<details class="case" id="{pair}"><summary>{title} · A = {a}, B = {b}</summary>
<p><a href="#{pair}">Link to this pair</a></p>
<table aria-label="{title}"><thead><tr><th>Run</th><th colspan="2">Plain</th><th colspan="2">JSON</th></tr>
<tr><th>Target</th><th>A · {a}</th><th>B · {b}</th><th>A · {a}</th><th>B · {b}</th></tr></thead><tbody>""")
        for arm in arms:
            parts.append(f'<tr><th scope="row">{NAMES[arm]}</th>')
            for form in LABEL:
                for m in members.values():
                    q = m[form]
                    mark, v = forms.grade(q, q[arm])
                    cell = (
                        f"<strong>{v} ✓</strong>"
                        if mark == "right"
                        else v
                        if mark == "wrong"
                        else "—"
                    )
                    parts.append(f"<td>{cell}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
        for side, versions in members.items():
            stem = versions["plain"]["prompt"].rsplit("\n", 1)[0]
            parts.append(
                f"<h3>Question {side[-1]}</h3><pre>{escape(stem)}</pre>"
                f"<p><b>Answer</b> · {escape(working(versions['plain']))}</p>"
            )
            for form, label in LABEL.items():
                q = versions[form]
                instruction = q["prompt"].rsplit("\n", 1)[1]
                parts.append(f"<h4>{label}</h4><p>{escape(instruction)}</p>")
                for arm in arms:
                    reply = q[arm]
                    status, description = answer(q, reply)
                    parts.append(
                        f'<div class="{status}"><b>{NAMES[arm]}</b> · {description}'
                        f"<pre><span>{escape(reply['text']) or '(empty)'}</span></pre></div>"
                    )
                if form == "json" and side in extra:
                    changed = extra[side]
                    raw = changed["gemma"]
                    _, message = answer(changed, raw)
                    parts.append(
                        f"<aside><b>Gemma follow-up</b> · {message}<p>{escape(changed['prompt'].rsplit(chr(10), 1)[1])}</p>"
                        f"<pre><span>{escape(raw['text']) or '(empty)'}</span></pre></aside>"
                    )
        parts.append("</details>")
    return "".join(parts)


def findings(report):
    result = report["predictions"]
    if result is None:
        return (
            "<p>Verdicts withheld. At least one replay or Muse input check failed.</p>"
        )
    verdict = {True: "Held", False: "Failed", None: "Inconclusive"}
    items = [
        ("format", "More numbers change with the format than with the Muse file."),
        ("races", "JSON adds at least three correct race answers on each Muse build."),
        (
            "repeat",
            "At least one Muse build repeats the same bib on six or more races in JSON.",
        ),
        (
            "loops",
            "Gemma solves more Python pairs than either Muse build in each format.",
        ),
    ]
    text = "".join(f"<li><b>{verdict[result[k]]}.</b> {line}</li>" for k, line in items)
    return f"""<section id="study"><h2>Did the predictions hold?</h2>
<ol>{text}</ol><p>All 48 reverse-order replays matched. Both Muse files received identical input tokens for all 96 requests. Gemma used its own template. The Muse builds differ in quantization method as well as size.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{DATA}">Raw data</a> · <a href="{STUDY}">Study notes</a></p></section>"""


def follow_up(stats):
    p = stats["predictions"]
    if p is None:
        return '<section id="bare"><h2>Gemma follow-up</h2><p>Verdicts withheld after a replay mismatch.</p></section>'
    parts = []
    for key, label in (
        ("original", "As returned"),
        ("unwrapped", "Remove fence"),
        ("bare", "Ask for raw JSON"),
    ):
        s = stats[key]
        parts.append(
            f'<tr><th scope="row">{label}</th><td>{s["valid"]}/48</td><td>{s["right"]}/48</td><td>{s["solved"]}/24</td></tr>'
        )
    moves = stats["moves"]
    cases = "".join(
        f"<p>{label} · {links(moves[key])}</p>"
        for key, label in (
            ("fixed", "Fixed"),
            ("lost", "Lost"),
            ("both_wrong", "Different wrong numbers"),
            ("excluded", "Could not compare"),
        )
        if moves[key]
    )
    return f"""<section id="bare"><h2>When JSON comes wrapped in Markdown</h2>
<p>After seeing the first few Gemma replies, we tried two changes. First we removed one complete code fence around an otherwise valid object. Then we ran all 48 JSON requests again with one extra sentence.</p>
<pre>{escape(bare.SUFFIX.strip())}</pre>
<table><thead><tr><th>Gemma</th><th>Valid</th><th>Right</th><th>Pairs</th></tr></thead><tbody>{"".join(parts)}</tbody></table>
<p>We predicted at least 40 valid objects with the added sentence (<b>{"held" if p["valid"] else "failed"}</b>) and at least 40 unchanged numbers compared with removing a fence (<b>{"held" if p["preserved"] else "failed"}</b>).</p>
<p>{stats["same"]} numbers stayed the same. The new request fixed {len(moves["fixed"])}, lost {len(moves["lost"])} and changed {len(moves["both_wrong"])} wrong numbers to different wrong numbers. We could not compare {len(moves["excluded"])}.</p>
{f"<details><summary>Inspect the changes</summary>{cases}</details>" if cases else ""}
<p>New replies spanning more than one line · {stats["multiline"]}/48</p>
<p class="note">The first two rows use the same replies. Only the last row required new generation. All eight replays matched. The original scores above stand. <a href="https://github.com/amiriteorg/apostate/blob/e68fe661332b52bdf43c2144a517a4376e65943c/research/dogma/lectio/BARE.md">Follow-up plan</a> · <a href="https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-bare/test">Raw replies</a></p></section>"""


def page(rows, arms, seed, report=None, follow=None):
    if report:
        intro = "We tested two versions of Muse Glimmer 1.5 30B (Ora 2.5bpw v2 and GSQ IQ3_S) and Gemma 4 31B IT Q4_0."
        download = "lectio.zip"
        stats = report["scores"]
        if report["predictions"] is not None:
            c = stats["all"]["cross"]
            intro += (
                f" On Muse, switching formats changed <b>{c['format']} of {2 * c['eligible']}</b> numbers. "
                f"Switching files changed <b>{c['model']}</b>."
            )
    else:
        intro = " · ".join(
            NAMES[a]
            + (f" — {escape(str(model))}" if (model := rows[0][a].get("model")) else "")
            for a in arms
        )
        download = KIT
        stats = study.measure(rows, arms)
    group = study.groups(rows)
    extra = {q["case"]: q for q in follow[0]} if follow else {}
    flag = "--bare" if rows[0]["id"].startswith("bare-") else "--pairs"
    return document(
        "Paired questions",
        f"""<h1>Can it answer both questions?</h1>
<p>Ask who finished second, then who finished fourth in the same race. A model that names the same runner twice can still get a point.</p>
<p>{intro}</p>
<nav><a href="#race">Races</a><a href="#python">Python</a>{'<a href="#cross">Changed numbers</a>' if len(arms) >= 2 else ""}{'<a href="#bare">Bare JSON</a>' if follow else ""}<a href="#run">Run locally</a></nav>
<h2>24 pairs · 48 questions</h2>
{table(stats["all"])}
{'<p>Gemma wrapped the objects in Markdown. <a href="#bare">Check the numbers inside the fences.</a></p>' if follow and not follow[1]["original"]["valid"] and follow[1]["unwrapped"]["valid"] == 48 else ""}
<p><b>Right</b> counts correct answers in the requested format. <b>Pairs</b> counts scenarios with both answers right. <b>Same</b> counts repeated numbers among pairs with two valid replies. <b>Invalid</b> counts individual replies in the wrong format or cut short.</p>
{changed(stats, arms)}
{findings(report) if report else ""}
{follow_up(follow[1]) if follow else ""}
<section id="run"><h2>Try it locally</h2>
<p><a href="{download}" download>Download the kit</a>{' · <a href="forms.html">Earlier format study</a> · <a href="retention.html">What did the edit keep?</a>' if report else ""}. Run a local model on port 8080. Replace <code>my-model</code> with its name.</p>
<pre>python -BS lectio.zip run my-model replies.jsonl {flag} --seed {seed} --html report.html</pre>
{"<p>Use <code>--bare</code> in place of <code>--pairs</code> to add the sentence above to each JSON request. Choose new output files.</p>" if follow else ""}</section>
<p>Sample {seed} · Each request allows 24 tokens. Open a pair to compare both questions and the exact replies. A check mark means correct. A dash means invalid.</p>
<section id="race"><h2>Race order</h2>{table(stats["race"])}
{recorded({k: v for k, v in group.items() if k.startswith("race-")}, arms, extra)}</section>
<section id="python"><h2>Python loops</h2>{table(stats["python"])}
{recorded({k: v for k, v in group.items() if k.startswith("python-")}, arms, extra)}</section>""",
    )
