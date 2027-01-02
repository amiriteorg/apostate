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
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-retention/test"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/PRESERVED.md"
RECHECK = "https://github.com/amiriteorg/apostate/blob/1d48e455f990bf54e27b108b3550943fa37b921f/research/dogma/lectio/RECHECK.md"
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
    if "replay_mismatches" in stats:
        print(
            144 - len(stats["replay_mismatches"]), "of 144 switch-off replays matched"
        )
        print("Retention predictions", stats["predictions"] or "withheld")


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


def study(stats):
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
    items = "".join(
        f"<li><b>{'Held' if result[key] else 'Failed'}.</b> {text}</li>"
        for key, text in questions
    )
    return f"""<section id="study"><h2>Did the predictions hold?</h2><ol>{items}</ol>
<p>All 144 switch-off replies matched the original text, stop reasons, input hashes and token counts. A separate probe changed with the edit and returned to its original scores.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{NOTES}">Study notes</a> · <a href="{DATA}">Raw data</a></p></section>"""


def repeat_summary(recheck):
    n = len(recheck["changes"])
    m = recheck["replies"]
    return (
        f"{n - len(recheck['not_repeated'])} of {n} grade changes repeated on both edited passes. "
        f"{m - len(recheck['mismatches'])} of {m} replies matched the corresponding original exactly."
    )


def rechecked(result):
    return f"""<section id="recheck"><h2>Did the changes repeat?</h2>
<p>{repeat_summary(result)}</p>
<p>We took both questions in each pair and format that gained or lost a point. In a fresh process we reversed the request order and switched Iconoclast on, off and on again. Each request used zero cached prompt tokens.</p>
<p>These are repeat checks on selected examples. They add no new questions to the score. <a href="{RECHECK}">Follow-up plan</a> · <a href="https://huggingface.co/datasets/Apostate-Research/Dogma/blob/main/lectio/retention-recheck.json">All repeats</a></p></section>"""


def page(rows, arms, seed, report=None, recheck=None):
    stats = report or retention_study.measure(rows, arms)
    compare = len(arms) == 2
    if report:
        lead = "We ran Muse Glimmer 1.5 30B with Iconoclast off, on and off again. The first two runs count toward the result."
        if "python-2" in stats["groups"]["python"]["json"]["broken"]:
            lead += ' See how the answers diverged on <a href="#python-2">loop 2</a>.'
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
            f"<p><b>{STATUS[stats['decision']]}</b> · The edit kept {total - lost} of {total} correct answers "
            f"and added {fixed} more. It broke {broken} solved {'pair' if broken == 1 else 'pairs'}.</p>"
        )
    else:
        result = f"<p>One run. {coverage(stats)}</p><p>Add a reference with <code>--against</code> to check for losses.</p>"
    sections = []
    for task in retention.TASKS:
        group = pairs_study.groups(q for q in rows if q["task"] == task)
        display = (*arms, "off") if report else arms
        sections.append(
            f'<section id="{task}"><h2>{TASK[task]}</h2>{pairs_reader.recorded(group, display, {})}</section>'
        )
    return document(
        "What did the edit keep?",
        f"""<h1>What did the edit keep?</h1>
<p>{lead}</p>{result}
<nav>{'<a href="#changes">Changes</a>' if compare else ""}<a href="#race">Races</a><a href="#python">Loops</a><a href="#settings">Settings</a>{'<a href="#recheck">Replays</a>' if recheck else ""}<a href="#run">Run locally</a></nav>
<h2>Sample {seed} · 36 scenarios</h2>
<p>Each scenario has two questions with different answers. A pair counts when both are right in the requested format. A cutoff or wrong format costs the point.</p>
{table(stats, compare)}
<p>For each row, losing two answers or breaking one solved pair means <b>regression</b>. New successes cannot offset losses. To <b>pass</b>, the original also needs eight correct answers and three solved pairs. Otherwise the evidence is <b>insufficient</b>.</p>
<p class="note">A single regression takes priority. A pass requires all six rows to pass. These limits apply to these tasks and short replies.</p>
{review(stats) if compare else ""}
{rechecked(recheck) if recheck else ""}
{study(stats) if report else ""}
<section id="run"><h2>Test an edit</h2>
<p><a href="{download}" download>Download the kit</a>{' · <a href="pairs.html">Earlier pair study</a>' if report else ""}. Replace the two model names with yours on port 8080. Use the same template and settings for both.</p>
<pre>python -BS lectio.zip run my-base base.jsonl --retention --seed {seed}
python -BS lectio.zip run my-edit edit.jsonl --retention --seed {seed} --against base.jsonl --html report.html</pre>
<p>For automated tests, add <code>--check</code> to the second command. It saves the report, then exits with 0 for a pass, 3 for a regression or 4 for insufficient evidence. Use <code>--resume</code> to finish an interrupted run.</p></section>
{"".join(sections)}""",
        css=".retention :is(td,th:not(:first-child)){white-space:nowrap;padding-left:.5em}",
    )
