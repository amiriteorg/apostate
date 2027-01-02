# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show the paired race prompts and replies with only the moved fact highlighted."""

from html import escape

import position
from forms_reader import answer
from show_lectio import KIT, NAMES, document

import pairs
import pairs_reader

PLAN = "https://github.com/amiriteorg/apostate/blob/2d18f92f2cbab8e0d497eb67d5dd2901876a7947/research/dogma/lectio/POSITION.md"
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-position/test"
NOTES = (
    "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/REPEATED.md"
)


def summary(seed, stats, arms):
    print(f"Sample {seed} · Winner's fact second → last")
    for arm in arms:
        s = stats[arm]
        a, b = s["slots"]["second"], s["slots"]["last"]
        print(
            f"{NAMES[arm]} · winner {a['winner']} → {b['winner']} of 24 · "
            f"right {a['right']} → {b['right']} · invalid {a['invalid']} → {b['invalid']}"
        )
        print(
            f"{len(s['to_winner'])} switched to the winner · {len(s['from_winner'])} away · "
            f"more winner replies in {len(s['more'])}/12 races · "
            f"{len(s['changed'])}/{s['comparable']} valid numbers changed"
        )


def results(label, scores):
    rows = []
    for slot, s in scores["slots"].items():
        rows.append(
            f'<tr><th scope="row">{slot.title()}</th><td>{s["winner"]}</td><td>{s["right"]}</td><td>{s["invalid"]}</td></tr>'
        )
    more, fewer = len(scores["more"]), len(scores["fewer"])
    links = []
    for name, key in (
        ("Switched to the winner", "to_winner"),
        ("Switched away", "from_winner"),
        ("Correct answers lost", "lost"),
        ("Correct answers gained", "fixed"),
        ("Changed numbers", "changed"),
    ):
        links.append(
            f"<p>{name} · {len(scores[key])}<br>{pairs_reader.links(scores[key])}</p>"
        )
    return f"""<h2>{escape(label)}</h2>
<table><thead><tr><th>Fact order</th><th>Winner</th><th>Right</th><th>Invalid</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>Moving the fact to the end switched {len(scores["to_winner"])} replies to the winner and {len(scores["from_winner"])} away. The model named the winner more often in {more} races, less often in {fewer} and equally often in {12 - more - fewer}.</p>
<p>The number changed on {pairs_reader.ratio(len(scores["changed"]), scores["comparable"])} questions with two valid replies.</p>
<details><summary>Find questions by outcome</summary>{"".join(links)}</details>"""


def study(report):
    results = report["predictions"]
    if results is None:
        return "<p>Predictions withheld because a reverse replay differed.</p>"
    items = []
    for key, prediction in (
        ("winner", "At least six more replies will name the winner."),
        ("races", "More replies will name the winner in at least seven races."),
        ("numbers", "At least 12 numbers will change with all 24 comparisons valid."),
    ):
        status = {True: "Held", False: "Failed", None: "Withheld"}[results[key]]
        items.append(f"<li><b>{status}.</b> {prediction}</li>")
    return f"""<section><h2>Did the predictions hold?</h2><ol>{"".join(items)}</ol>
<p>All eight controls from races 1 and 12 matched in reverse order. These checks add no new questions.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{DATA}">Raw data</a> · <a href="{NOTES}">Study notes</a> · <a href="replication.html">Iconoclast study</a></p>
<p>Next · <a href="wording.html">What if the winner comes second in the sentence?</a></p></section>"""


def examples(rows, arms):
    parts = []
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        q = group[0]
        order = pairs.finish_order(q["prompt"])
        moved = f"{order[0]} beat {order[1]}."
        parts.append(
            f'<details class="case" id="{q["pair"]}"><summary>Race {i // 4 + 1} · finish order {" → ".join(order)}</summary>'
        )
        for item in sorted(group, key=lambda x: (x["case"], x["slot"] == "last")):
            prompt = escape(item["prompt"]).replace(moved, f"<b>{moved}</b>")
            parts.append(
                f"<h4>Question {item['case'][-1]} · fact {item['slot']} · key {item['expected']}</h4><pre>{prompt}</pre>"
            )
            for arm in arms:
                r = item[arm]
                mark, label = answer(item, r)
                if mark == "wrong" and r["text"].strip() == item["winner"]:
                    label = "Wrong · winner"
                parts.append(
                    f'<div class="{mark}">{NAMES[arm]} · {label}<pre><span>{escape(r["text"]) or "(empty)"}</span></pre></div>'
                )
        parts.append("</details>")
    return "".join(parts)


def page(rows, arms, seed, report=None):
    stats = report["scores"] if report else position.measure(rows, arms)
    tables = []
    for arm in arms:
        model = rows[0][arm].get("model")
        label = (
            "Muse Glimmer 1.5 30B · Ora"
            if report
            else NAMES[arm] + (f" · {model}" if model else "")
        )
        tables.append(results(label, stats[arm]))
    title = "Does fact order change the answer?"
    example = ""
    if (
        report
        and not report["replay_mismatches"]
        and "race-12B" in stats["ora"]["lost"]
    ):
        example = ' See <a href="#race-12">race 12B</a>, where Muse switched from fourth place to the winner.'
    return document(
        title,
        f"""<h1>{title}</h1>
<p>Ask who finished second and fourth in each of 12 races. Move one fact from second to last in the prompt. The standings stay the same.{example}</p>
<p>Sample {seed} · Each row counts the same 24 questions. <b>Winner</b> counts valid replies naming the first-place runner. That answer is always wrong.</p>
<nav><a href="#races">Inspect races</a><a href="#run">Run locally</a></nav>
{"".join(tables)}
{study(report) if report else ""}
<section id="run"><h2>Try a local model</h2>
<p><a href="{"lectio.zip" if report else KIT}" download>Download the kit</a> and replace my-model with the name on your local chat server.</p>
<pre>python -BS lectio.zip run my-model answers.jsonl --position --seed {seed} --html report.html</pre></section>
<section id="races"><h2>Inspect the replies</h2>
<p>The sentence in bold is the only one that moves. Each race supplies two related questions.</p>
{examples(rows, arms)}</section>""",
        css=".case pre b{color:var(--red)}",
    )
