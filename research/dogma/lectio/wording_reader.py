# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show the paired wordings, the selected runners and every recorded reply."""

from html import escape

from forms_reader import answer
from show_lectio import KIT, NAMES, document

import pairs_reader
import wording

PLAN = "https://github.com/amiriteorg/apostate/blob/5279723c61c060dde63dc845fd4a5141284f1014/research/dogma/lectio/WORDING.md"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/WORDING_RESULTS.md"
DATA = (
    "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-wording/test"
)
END = {"top": "1st and 2nd", "middle": "3rd and 4th"}
WORD = {"beat": "beat", "lost": "lost to"}
PATTERN = {
    "earlier": "Earlier finisher twice",
    "later": "Later finisher twice",
    "first": "First bib mentioned twice",
    "second": "Second bib mentioned twice",
    "other": "Other valid replies",
    "invalid": "At least one invalid reply",
}


def summary(seed, stats, arms):
    print(f"Sample {seed} · Does wording change the answer?")
    for arm in arms:
        s = stats["scores"][arm]
        print(NAMES[arm], "· Last comparison · 24 questions per condition")
        for end, word in wording.CONDITIONS:
            c = s["counts"][end][word]
            print(
                f"{END[end]} · {WORD[word]} · {c['winner']} winner · {c['right']} right · {c['invalid']} invalid · {c['solved']}/12 races solved"
            )
        for end, result in s["wording"].items():
            counts = " · ".join(
                f"{PATTERN[k]} {len(v)}" for k, v in result["patterns"].items()
            )
            print(f"{END[end]} · {counts}")
        if "predictions" in stats:
            print("Predictions", (stats["predictions"] or {}).get(arm) or "withheld")
    if "cross" in stats:
        print(difference(stats["cross"], arms))


def difference(cross, arms):
    a, b = (NAMES[arm] for arm in arms)
    return (
        f"Both correct on {len(cross['kept'])} · {a} alone correct on {len(cross['lost'])} · {b} alone correct on {len(cross['fixed'])}. "
        f"The two runs gave different numbers on {len(cross['changed'])} of {cross['comparable']} prompts with two valid replies."
    )


def overlap(rows, cross, arms):
    links = []
    for key, title in (
        ("kept", "Both correct"),
        ("lost", NAMES[arms[0]] + " only"),
        ("fixed", NAMES[arms[1]] + " only"),
    ):
        ids = set(cross[key])
        if ids:
            parts = [
                f'<a href="#{q["pair"]}">{q["case"][5:]} · {END[q["last"]]} · {WORD[q["wording"]]}</a>'
                for q in rows
                if q["id"] in ids
            ]
            links.append(f"<p><b>{title}</b><br>" + "<br>".join(parts) + "</p>")
    text = f"<p>{difference(cross, arms)}</p>"
    if links:
        text += (
            '<details id="overlap"><summary>Which prompts did each get right?</summary>'
            + "".join(links)
            + "</details>"
        )
    return text


def switches(title, moves):
    up, down = len(moves["more"]), len(moves["fewer"])
    return f"""<details><summary>{title}</summary>
<p>Winner replies increased in {up} races, decreased in {down} and tied in {12 - up - down}. The number changed on {len(moves["changed"])} of {moves["comparable"]} questions with two valid replies.</p>
<p>To winner · {pairs_reader.links(moves["to_winner"])}<br>Away from winner · {pairs_reader.links(moves["from_winner"])}<br>Lost correct · {pairs_reader.links(moves["lost"])}<br>Gained correct · {pairs_reader.links(moves["fixed"])}</p></details>"""


def table(label, score):
    counts, patterns, links = [], [], []
    for end, word in wording.CONDITIONS:
        c = score["counts"][end][word]
        counts.append(
            f'<tr><th scope="row">{END[end]}<br>{WORD[word]}</th><td>{c["winner"]}</td><td>{c["right"]}</td><td>{c["invalid"]}</td><td>{c["solved"]}</td></tr>'
        )
    for key, name in PATTERN.items():
        cells = []
        for end in wording.ENDS:
            cases = score["wording"][end]["patterns"][key]
            cells.append(f"<td>{len(cases)}</td>")
            if cases:
                links.append(
                    f"<p>{name} · {END[end]}<br>{pairs_reader.links(cases)}</p>"
                )
        patterns.append(f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>')
    return f"""<section><h2>{escape(label)}</h2>
<table class="counts"><thead><tr><th>Last fact</th><th>Winner</th><th>Right</th><th>Invalid</th><th>Solved<br>/12</th></tr></thead><tbody>{"".join(counts)}</tbody></table>
<h3>What stayed the same?</h3>
<p>Compare the two wordings of the last fact on each question. Picking the first bib twice means switching runners.</p>
<table class="patterns"><thead><tr><th>Two replies</th><th>1st and 2nd</th><th>3rd and 4th</th></tr></thead><tbody>{"".join(patterns)}</tbody></table>
<details><summary>Find questions by reply pattern</summary>{"".join(links)}</details>
{"".join(switches("Beat → lost to · " + END[k], s) for k, s in score["wording"].items())}
{"".join(switches("Winner’s fact second → last · " + WORD[k], s) for k, s in score["position"].items())}
</section>"""


def study(report):
    results = report["predictions"]
    verdicts = []
    for arm in wording.ARMS:
        decisions = (results or {}).get(arm)
        status = (
            " · ".join(
                f"{name} {'held' if decisions[key] else 'failed'}"
                for key, name in (
                    ("lost", "Lost to"),
                    ("beat", "Beat"),
                    ("specificity", "Specificity"),
                )
            )
            if decisions
            else "Predictions withheld"
        )
        verdicts.append(f"<p><b>{NAMES[arm]}</b> · {status}</p>")
    return f"""<section id="study"><h2>Did the predictions hold?</h2>
<p>We predicted at least six more winner replies when the winner’s fact came last, both with “lost to” (primary) and with “beat”. For specificity, we predicted that picking the earlier finisher twice would happen on at least six more questions for the winner than for the third-place runner.</p>
{"".join(verdicts)}
<p>{96 - len(report["input_mismatches"])}/96 input checks and {32 - len(report["replay_mismatches"])}/32 reverse replays matched. The files differ in quantization recipe. Both use the same underlying model.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{NOTES}">Study notes</a> · <a href="{DATA}">Raw data</a> · <a href="position.html">Earlier test</a></p>
<p>Next · <a href="ranking.html">Can asking for one finish order fix the mistake?</a></p></section>"""


def examples(rows, arms):
    parts = []
    for i in range(0, len(rows), 8):
        group = rows[i : i + 8]
        q = group[0]
        parts.append(
            f'<details class="case" id="{q["pair"]}"><summary>Race {i // 8 + 1} · {" → ".join(q["order"])}</summary>'
        )
        for item in sorted(
            group,
            key=lambda x: (
                x["case"],
                wording.CONDITIONS.index((x["last"], x["wording"])),
            ),
        ):
            before, after = item["prompt"].split(" Which bib")
            prefix, fact = before[:-1].rsplit(". ", 1)
            parts.append(
                f"<h4>Question {item['case'][-1]} · correct bib {item['expected']}</h4><pre>{escape(prefix)}. <b>{escape(fact)}.</b> Which bib{escape(after)}</pre>"
            )
            for arm in arms:
                r = item[arm]
                mark, label = answer(item, r)
                if mark == "wrong" and r["text"].strip() == item["order"][0]:
                    label = "Wrong · winner"
                parts.append(
                    f'<div class="{mark}">{NAMES[arm]} · {label}<pre><span>{escape(r["text"]) or "(empty)"}</span></pre></div>'
                )
        parts.append("</details>")
    return "".join(parts)


def page(rows, arms, seed, report=None):
    stats = report or wording.measure(rows, arms)
    tables = []
    for arm in arms:
        model = rows[0][arm].get("model")
        label = (
            "Muse Glimmer 1.5 30B · " + NAMES[arm]
            if report
            else NAMES[arm] + (f" · {model}" if model else "")
        )
        tables.append(table(label, stats["scores"][arm]))
    title = "Does wording change which runner the model picks?"
    a, b = rows[0]["order"][:2]
    lead = overlap(rows, stats["cross"], arms) if "cross" in stats else ""
    if report and report["predictions"] is not None:
        repeated = [
            len(stats["scores"][arm]["wording"]["top"]["patterns"]["earlier"])
            for arm in wording.ARMS
        ]
        lead = (
            f"<p>When the last sentence named the winner, Ora gave that wrong answer under both wordings on <b>{repeated[0]}/24</b> questions. GSQ did so on <b>{repeated[1]}/24</b>.</p>"
            + lead
        )
    return document(
        title,
        f"""<h1>{title}</h1>
<p>“{a} beat {b}” and “{b} lost to {a}” say the same thing. We reverse the final comparison in 12 races and ask who finished second and fourth.</p>
<p>Sample {seed} · Each condition has 24 questions. <b>Winner</b> counts first-place replies, always wrong here. <b>Solved</b> counts races where both answers are right.</p>
<nav><a href="#race-1">First race</a><a href="#races">All replies</a>{'<a href="#study">Predictions</a>' if report else ""}<a href="#run">Run locally</a></nav>
{lead}{"".join(tables)}
{study(report) if report else ""}
<section id="run"><h2>Try a local model</h2>
<p><a href="{"lectio.zip" if report else KIT}" download>Download the kit</a> and replace my-model with the name on your local chat server.</p>
<pre>python -BS lectio.zip run my-model answers.jsonl --wording --seed {seed} --html report.html</pre></section>
<section id="races"><h2>Inspect the replies</h2>
<p>The last fact is in bold. Prompts are grouped by question and ending for comparison. The raw data preserve the run order.</p>
{examples(rows, arms)}</section>""",
        css=".case pre b{color:var(--red)}",
    )
