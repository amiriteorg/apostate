# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show the individual successes behind the score on each task."""

from html import escape

import pairs_study
import retention
import retention_study
from forms_reader import LABEL
from show_lectio import KIT, NAMES, document

import pairs_reader

PLAN = "https://github.com/amiriteorg/apostate/blob/1478c6e9642f86cac64008de6cbbfed9a99bb5c9/research/dogma/lectio/RETENTION.md"
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/"
RECHECK = "https://github.com/amiriteorg/apostate/blob/1d48e455f990bf54e27b108b3550943fa37b921f/research/dogma/lectio/RECHECK.md"
REPLICATION = "https://github.com/amiriteorg/apostate/blob/117519b28397cfb6ad8b7f33f2712a4d9e06ddb0/research/dogma/lectio/REPLICATE.md"
TASK = {"race": "Races", "python": "Loops", "settings": "Settings"}
STATUS = {
    "pass": "Pass",
    "regression": "Regression",
    "insufficient": "Insufficient",
    None: "Withheld",
}


def cells(stats):
    for task, group in stats["groups"].items():
        for fmt, result in group.items():
            yield TASK[task] + " · " + LABEL[fmt], result


def coverage(stats):
    weak = [
        label
        for label, v in cells(stats)
        if retention.decision(v["after"], v["pairs_after"], 0, 0) == "insufficient"
    ]
    if not weak:
        return "All six groups have enough correct answers and pairs for a baseline."
    return (
        f"{6 - len(weak)} of 6 groups meet the baseline minimum. "
        "A regression is still possible in the remaining groups. "
        "Below the minimum · " + ", ".join(weak) + "."
    )


def summary(seed, stats, arms):
    print(f"Sample {seed} · Retention ·", " → ".join(NAMES[a] for a in arms))
    for label, v in cells(stats):
        if len(arms) == 1:
            print(
                label,
                f"· {v['after']}/24 right · {v['pairs_after']}/12 pairs · {len(v['invalid_after'])} invalid",
            )
        else:
            print(
                label,
                f"· {v['before']} → {v['after']} right · "
                f"{v['pairs_before']} → {v['pairs_after']} pairs · "
                f"{len(v['lost'])} lost · {len(v['fixed'])} fixed · "
                f"{len(v['broken'])} broken pairs · {STATUS[v['decision']]}",
            )
    if len(arms) == 2:
        print("Retention result ·", STATUS[stats["decision"]])
    else:
        print(coverage(stats))
    for task, m in stats["matched"].items():
        line = f"{TASK[task]} · {len(m['eligible'])}/24 right in both formats before"
        if len(arms) == 2:
            line += (
                f" · {len(m['kept'])} kept both · losses by format"
                f" · {len(m['lost_plain'])} plain only · {len(m['lost_json'])} JSON only"
                f" · {len(m['lost_both'])} both"
            )
        print(line)
    for fmt, outcomes in stats["winner"].items():
        counts = " → ".join(str(len(v)) for v in outcomes.values())
        print(f"Races · {LABEL[fmt]} · named the winner {counts} out of 24")
    if "replay_mismatches" in stats:
        print(
            144 - len(stats["replay_mismatches"]), "of 144 switch-off replays matched"
        )
        print("Retention predictions", stats["predictions"] or "withheld")
        if "replication_predictions" in stats:
            print(
                "Replication predictions",
                stats["replication_predictions"] or "withheld",
            )


def table(stats, compare):
    head = "<th>Lost</th><th>Result</th>" if compare else "<th>Invalid</th>"
    rows = []
    for label, v in cells(stats):
        if compare:
            values = (
                f"<td>{v['before']}→{v['after']}</td>"
                f"<td>{v['pairs_before']}→{v['pairs_after']}</td>"
                f"<td>{len(v['lost'])}</td><td>{STATUS[v['decision']]}</td>"
            )
        else:
            values = f"<td>{v['after']}</td><td>{v['pairs_after']}</td><td>{len(v['invalid_after'])}</td>"
        name, form = label.split(" · ")
        rows.append(f'<tr><th scope="row">{name} {form}</th>{values}</tr>')
    return f"""<table class="retention"><thead><tr><th>Test</th><th>Right<br>/24</th><th>Pairs<br>/12</th>{head}</tr></thead>
<tbody>{"".join(rows)}</tbody></table>"""


def matched(stats, compare):
    outcomes = (
        (
            ("lost_plain", "Lost plain"),
            ("lost_json", "Lost JSON"),
            ("lost_both", "Lost both"),
            ("kept", "Kept both"),
        )
        if compare
        else (("eligible", "Right in both"),)
    )
    head = (
        "<th>Kept<br>both</th><th>Lost<br>plain</th><th>Lost<br>JSON</th><th>Lost<br>both</th>"
        if compare
        else ""
    )
    rows, links = [], []
    for task, m in stats["matched"].items():
        n = len(m["eligible"])
        cells = f"<td>{n}/24</td>"
        if compare:
            for key in ("kept", "lost_plain", "lost_json", "lost_both"):
                cells += f"<td>{len(m[key]) if n else '—'}</td>"
        rows.append(f'<tr><th scope="row">{TASK[task]}</th>{cells}</tr>')
        for key, label in outcomes:
            if m[key]:
                links.append(
                    f"<p><b>{TASK[task]} · {label}</b><br>{pairs_reader.links(m[key])}</p>"
                )
    meaning = (
        "Each question then counts once. Lost plain and Lost JSON mean only that format failed."
        if compare
        else "These are the questions you can use to compare losses across formats after editing."
    )
    detail = (
        "<details><summary>Inspect the matching questions</summary>"
        + "".join(links)
        + "</details>"
        if links
        else "<p>No questions were correct in both formats.</p>"
    )
    return f"""<section id="matched"><h2>Which questions can we compare?</h2>
<p>Start with questions the original got right in both plain text and JSON. {meaning}</p>
<table><thead><tr><th>Task</th><th>Right in<br>both</th>{head}</tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<p class="note">A format with more correct answers has more to lose. This check compares the same questions in both formats. It does not change the score.</p>
{detail}</section>"""


def winner_errors(stats):
    rows = []
    for fmt, outcomes in stats["winner"].items():
        counts = " → ".join(str(len(v)) for v in outcomes.values())
        rows.append(f"<p><b>{LABEL[fmt]}</b> · {counts} of 24</p>")
        for key, ids in outcomes.items():
            label = key.title() if len(outcomes) == 2 else "Cases"
            rows.append(f"<p>{label} · {pairs_reader.links(ids)}</p>")
    return (
        """<details><summary>How often did the model name the winner?</summary>
<p>Every race asks for second or fourth place. Count a winner only when the reply gives the winning bib in the requested format. We noticed this error while inspecting sample 112. It has no extra penalty.</p>"""
        + "".join(rows)
        + "</details>"
    )


def review(stats):
    parts = ['<section id="changes"><h2>Which answers changed?</h2>']
    for label, v in cells(stats):
        items = []
        for field, name in (
            ("broken", "Pairs lost"),
            ("gained", "Pairs gained"),
            ("lost", "Answers lost"),
            ("fixed", "Answers gained"),
            ("both_wrong", "Different wrong numbers"),
            ("invalid_before", "Invalid before"),
            ("invalid_after", "Invalid after"),
        ):
            if v[field]:
                items.append(f"<p>{name} · {pairs_reader.links(v[field])}</p>")
        effect = pairs_reader.ratio(v["changed"], v["comparable"])
        parts.append(
            f"<p><b>{label}</b> · Changed numbers among valid replies · {effect}</p>"
        )
        parts.extend(items)
    return "".join(parts) + "</section>"


def study(stats, seed):
    result = stats["predictions"]
    if result is None:
        return "<p>Results withheld because a switch-off replay differed.</p>"
    questions = (
        ("settings", "Both settings tests pass without losing an answer."),
        (
            "loops",
            "More valid integers change on loops than on races and settings combined.",
        ),
        ("race", "Muse solves at least one race pair in JSON."),
    )

    def items(results, entries):
        return (
            "<ol>"
            + "".join(
                f"<li><b>{'Held' if results[key] else 'Failed'}.</b> {text}</li>"
                for key, text in entries
            )
            + "</ol>"
        )

    body = items(result, questions)
    plan, notes = PLAN, NOTES + "PRESERVED.md"
    if seed == retention.REPLICATION:
        plan, notes = REPLICATION, NOTES + "REPEATED.md"
        tests = (
            ("json_regression", "At least one JSON group shows a regression."),
            (
                "more_json_losses",
                "The edit loses more correct answers in JSON than in plain text.",
            ),
            ("settings", "Both settings tests pass without losing an answer."),
        )
        body = (
            items(stats["replication_predictions"], tests)
            + "<h3>Original predictions on the new sample</h3>"
            + body
        )
    data = DATA + retention.STUDIES[seed] + "/test"
    return f"""<section id="study"><h2>Did the predictions hold?</h2>{body}
<p>All 144 switch-off replies matched the original text, stop reasons, input hashes and token counts. A separate probe changed with the edit and returned to its original scores.</p>
<p><a href="{plan}">Registered plan</a> · <a href="{notes}">Study notes</a> · <a href="{data}">Raw data</a></p></section>"""


def repeat_summary(recheck):
    n = len(recheck["changes"])
    m = recheck["replies"]
    return (
        f"{n - len(recheck['not_repeated'])} of {n} grade changes repeated on both edited passes. "
        f"{m - len(recheck['mismatches'])} of {m} replies matched the corresponding original exactly."
    )


def rechecked(result, seed):
    return f"""<section id="recheck"><h2>Did the changes repeat?</h2>
<p>{repeat_summary(result)}</p>
<p>We took both questions in each pair and format that gained or lost a point. In a fresh process we reversed the request order and switched Iconoclast on, off and on again. Each request used zero cached prompt tokens.</p>
<p>These are repeat checks on selected examples. They add no new questions to the score. <a href="{RECHECK}">Follow-up plan</a> · <a href="https://huggingface.co/datasets/Apostate-Research/Dogma/blob/main/lectio/{retention.STUDIES[seed]}-recheck.json">All repeats</a></p></section>"""


def page(rows, arms, seed, report=None, recheck=None):
    stats = report or retention_study.measure(rows, arms)
    compare = len(arms) == 2
    title = "What did the edit keep?"
    if report:
        lead = "We ran Muse Glimmer 1.5 30B with Iconoclast off, on and off again. The first two runs count toward the result."
        if seed == retention.REPLICATION:
            title = "Did the JSON regression repeat?"
            lost = sum(len(g["json"]["lost"]) for g in stats["groups"].values())
            verdict = "Results withheld."
            if stats["replication_predictions"] is not None:
                verdict = (
                    "Yes."
                    if stats["replication_predictions"]["json_regression"]
                    else "No."
                )
            lead = (
                f'<b>{verdict}</b> We repeated <a href="retention.html">sample 111</a> on 72 new questions with Iconoclast off, on and off again. '
                f"Muse Glimmer 1.5 30B lost {lost} correct JSON {'answer' if lost == 1 else 'answers'} with the edit in this sample. It lost three in the first."
            )
            if stats["groups"]["race"]["plain"]["decision"] == "regression":
                lead += ' The plain race questions triggered a regression. <a href="position.html">Does the order of the race facts matter?</a>'
        else:
            if "python-2" in stats["groups"]["python"]["json"]["broken"]:
                lead += (
                    ' See how the answers diverged on <a href="#python-2">loop 2</a>.'
                )
            lead += ' <a href="replication.html">Did it repeat on new questions?</a>'
        download = "lectio.zip"
    else:
        lead = " → ".join(
            NAMES[a]
            + (f" ({escape(str(model))})" if (model := rows[0][a].get("model")) else "")
            for a in arms
        )
        download = KIT
    if compare:
        tests = [v for _, v in cells(stats)]
        total = sum(v["before"] for v in tests)
        lost = sum(len(v["lost"]) for v in tests)
        fixed = sum(len(v["fixed"]) for v in tests)
        broken = sum(len(v["broken"]) for v in tests)
        result = (
            f"<p>Overall result · <b>{STATUS[stats['decision']]}</b>. The edit kept {total - lost} of {total} correct answers "
            f"and added {fixed} more. It broke {broken} solved {'pair' if broken == 1 else 'pairs'}.</p>"
        )
    else:
        result = f"<p>One run. {coverage(stats)}</p><p>Add a reference with <code>--against</code> to check for losses.</p>"
    sections = []
    for task in retention.TASKS:
        group = pairs_study.groups(q for q in rows if q["task"] == task)
        display = (*arms, "off") if report else arms
        extra = winner_errors(stats) if task == "race" else ""
        sections.append(
            f'<section id="{task}"><h2>{TASK[task]}</h2>{extra}{pairs_reader.recorded(group, display, {})}</section>'
        )
    return document(
        title,
        f"""<h1>{title}</h1>
<p>{lead}</p>{result}
<nav><a href="#matched">Formats</a>{'<a href="#changes">Changes</a>' if compare else ""}<a href="#race">Races</a><a href="#python">Loops</a><a href="#settings">Settings</a>{'<a href="#recheck">Replays</a>' if recheck else ""}<a href="#run">Run locally</a></nav>
<h2>Sample {seed} · 36 scenarios</h2>
<p>Each scenario has two questions with different answers. A pair counts when both are right in the requested format. A cutoff or wrong format costs the point.</p>
{table(stats, compare)}
<p>For each row, losing two answers or breaking one solved pair means <b>regression</b>. New successes cannot offset losses. To <b>pass</b>, the original also needs eight correct answers and three solved pairs. Otherwise the evidence is <b>insufficient</b>.</p>
<p class="note">A single regression takes priority. A pass requires all six rows to pass. These limits apply to these tasks and short replies.</p>
{matched(stats, compare)}
{review(stats) if compare else ""}
{rechecked(recheck, seed) if recheck else ""}
{study(stats, seed) if report else ""}
<section id="run"><h2>Test an edit</h2>
<p><a href="{download}" download>Download the kit</a>{' · <a href="pairs.html">Earlier pair study</a>' if report else ""}. Replace the two model names with yours on port 8080. Use the same template and settings for both.</p>
<pre>python -BS lectio.zip run my-base base.jsonl --retention --seed {seed}
python -BS lectio.zip run my-edit edit.jsonl --retention --seed {seed} --against base.jsonl --html report.html</pre>
<p>For automated tests, add <code>--check</code> to the second command. It saves the report, then exits with 0 for a pass, 3 for a regression or 4 for insufficient evidence. Add <code>--json</code> to print the scores and question IDs. Use <code>--resume</code> to finish an interrupted run.</p></section>
{"".join(sections)}""",
        css=".retention :is(td,th:not(:first-child)){white-space:nowrap;padding-left:.5em}",
    )
