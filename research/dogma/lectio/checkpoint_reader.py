# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the recorded checkpoint experiment or compare two local cache probes."""

import json
from html import escape

import forms
import stability
from lectio import check, read
from show_lectio import document
from stability_reader import label

import checkpoints as cp

ROOT = "https://github.com/amiriteorg/apostate/blob/"
PLAN = (
    ROOT
    + "18cb19918c822287ee07a516631076dfbf9fb0fb/research/dogma/lectio/CHECKPOINTS.md"
)
FOLLOW = (
    ROOT + "8feeff1b5dc300a7696a4ff0912ec965ff3b9a85/research/dogma/lectio/SPLIT.md"
)
NOTES = ROOT + "main/research/dogma/lectio/CHECKPOINTS_RESULTS.md"
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-checkpoints/test"
NAMES = {"ora": "Muse Ora", "gsq": "Muse GSQ", "gemma": "Gemma 31B"}
COMPARISONS = {
    "on": "Repeat with 32",
    "off": "Repeat with 0",
    "fresh": "Fresh across settings",
}


def totals(stats, arm):
    for key in COMPARISONS:
        changed = [group[arm][key]["change"] for group in stats["cases"].values()]
        yield f"{changed.count(True)}/{len(changed) - changed.count(None)}"


def summary(stats):
    print("Checkpoints · changed replies / stable comparisons · six questions")
    print("             Repeat at 32   Repeat at 0    Fresh at 32 vs 0")
    for a in cp.ARMS:
        print(f"{NAMES[a]:13}" + "".join(f"{n:<15}" for n in totals(stats, a)).rstrip())


def run(args):
    check(
        args.off or (not args.on and not args.check_fresh),
        "Give both cache reports, or neither to replay the study",
    )
    if args.on:
        stats = cp.compare_probes(
            json.loads(args.on.read_bytes()), json.loads(args.off.read_bytes())
        )
        if args.json:
            print(json.dumps(stats))
        else:
            print("Fresh replies across settings · " + stats["fresh"])
            for k in ("on", "off"):
                s = stats[k]
                print(
                    f"Checkpoints {k} · {s['reused']} tokens reused · {s['changes']}/2 repeats changed · {s['fresh_variants']} fresh variants · {s['cut']} cut short"
                )
        if args.check_fresh and stats["fresh"] != "same":
            raise SystemExit(3 if stats["fresh"] == "changed" else 4)
        return
    rows, stats = cp.verify()
    if args.json:
        print(json.dumps(stats))
        return
    summary(stats)
    for q in rows:
        for a, scores in stats["cases"][q["id"]].items():
            for kind, comparison in scores.items():
                if comparison["change"] is not False:
                    print(q["id"], NAMES[a], COMPARISONS[kind], comparison["grade"])
    print("Ora · no reuse · loop 2A")
    for limit, study in stats["split"].items():
        print(f"Batch limit {limit} · " + " / ".join(study[rows[1]["id"]]["answers"]))


def token_note(score, records, key, i, j):
    if score["change"] is None:
        return f"<p>{COMPARISONS[key]} · the orders disagreed. Comparison withheld.</p>"
    if not score["change"]:
        return ""

    def gap(token):
        a, b = token["top"]
        return f"<code>{escape(a['text'])}</code> over <code>{escape(b['text'])}</code> by {a['logp'] - b['logp']:.4f}"

    notes = []
    for offset, n in enumerate(score["first"]):
        if n is None:
            notes.append("no shared trace position differs")
        else:
            left, right = [gap(records[k + 2 * offset]["trace"][n - 1]) for k in (i, j)]
            notes.append(f"token {n} · {left}, then {right}")
    text = (
        notes[0]
        if notes[0] == notes[1]
        else "Forward " + notes[0] + ". Reverse " + notes[1]
    )
    return f"<p>{COMPARISONS[key]} · {text}.</p>"


def grade_label(q, reply):
    if reply["finish"] == "length":
        return "cut"
    if stability.grade(q, reply):
        return "right"
    if q["form"] != "list" and forms.grade(q, reply) == ("other", q["expected"]):
        return "format"
    return "wrong"


def case(q, stats):
    blocks = []
    for arm in cp.ARMS:
        records = q[arm]
        scores = stats[arm]
        lines = []
        for r in records:
            reuse = str(r["cached"]) if r["cache_prompt"] else "off"
            parts = " + ".join(map(str, r["chunks"]))
            grade = grade_label(q, r)
            lines.append(
                f"""<tr><td>{r["checkpoints"]} · {r["direction"][0].upper()}</td><td>{reuse}</td><td>{parts}</td><td><code>{escape(r["text"])}</code></td><td>{grade}</td></tr>"""
            )
        notes = "".join(
            token_note(scores[k], records, k, i, j)
            for k, i, j in (("on", 0, 1), ("off", 4, 5), ("fresh", 0, 4))
        )
        blocks.append(f"""<h3>{NAMES[arm]} · {records[0]["input"]} input tokens</h3>
<table><thead><tr><th>Limit · run</th><th>Reused</th><th>Processed</th><th>Answer</th><th>Grade</th></tr></thead>
<tbody>{"".join(lines)}</tbody></table>
{notes or "<p>The same reply every time.</p>"}""")
    return f"""<details class="case" id="{q["id"]}"><summary>{label(q)}</summary>
<pre class="prompt">{escape(q["prompt"])}</pre>
<p>Expected value · <b>{escape(q["expected"])}</b></p>{"".join(blocks)}</details>"""


def page(rows, stats):
    table = "".join(
        f"<tr><th>{NAMES[a]}</th>"
        + "".join(f"<td>{n}</td>" for n in totals(stats, a))
        + "</tr>"
        for a in cp.ARMS
    )
    split = json.loads(read("checkpoints-split.json"))
    limits = []
    for limit, run in split.items():
        for r in run["replies"]:
            limits.append(
                f"""<tr><td>{limit}</td><td>{r["id"].split("-")[-1][:2]}</td><td>{r["direction"]}</td><td><code>{escape(r["text"])}</code></td></tr>"""
            )
    title = "Can a prompt split change the answer?"
    return document(
        title,
        f"""<h1>{title}</h1>
<p>Two requests. The same 228 input tokens. Neither reused any work from an earlier request. Muse Glimmer 1.5 30B Ora said <strong>42</strong> when the server processed 224 tokens and then four. It said <strong>62</strong> when the server processed all 228 together.</p>
<p><a href="#retention-111-python-2A/json">Check the loop</a>. It adds 14 + 8 + 20. The right answer is 42.</p>
<nav><a href="#split">Batch test</a><a href="#all">All replies</a><a href="#local">Try it</a><a href="{NOTES}">Research notes</a></nav>
<section><h2>Which answers changed?</h2>
<p>A checkpoint saves intermediate model state. We let llama.cpp save up to 32 checkpoints per slot, then compared that setting with zero. Each question ran fresh followed by a repeat requesting reuse. We repeated the test in reverse order.</p>
<table class="counts"><thead><tr><th>Build</th><th>Repeat at 32</th><th>Repeat at 0</th><th>Fresh at 32 vs 0</th></tr></thead><tbody>{table}</tbody></table>
<p>Each cell counts changed replies over questions that repeated consistently. The first two columns compare fresh and repeat requests within a setting. The last compares two fresh requests. A different reply can still earn the same grade.</p>
<p>With 32 checkpoints the server reused tokens on all 36 repeats. With zero it reused none. Both Muse builds changed two fresh replies across settings. Only Ora lost a correct answer in that comparison.</p>
<p>We selected three known changes and three controls. These six questions cannot estimate how often a model changes its mind.</p></section>
<section id="split"><h2>Change only the batch limit</h2>
<p>After seeing the Ora results we ran two loops of equal length again. We disabled checkpoints and prompt reuse, then changed the maximum number of tokens the server could process at once. Loop 1B should give 55. Loop 2A should give 42.</p>
<table><thead><tr><th>Limit</th><th>Loop</th><th>Run</th><th>Answer</th></tr></thead><tbody>{"".join(limits)}</tbody></table>
<p>Reducing the batch limit from 224 to 223 changed loop 2A from 42 to 62 both times. The control stayed at 55. These 12 replies belong to the <a href="{FOLLOW}">separate follow-up</a>.</p></section>
<section id="all"><h2>All 144 original replies</h2>
<p>F and R mark forward and reverse order. In the reuse column, “off” means we forbade reuse. A zero means the server reused no tokens despite the request. The next column shows each group of newly processed tokens.</p>
<p>“Format” means the number was right but the reply broke the requested format. For example, Gemma wrapped the JSON for loop 1B in Markdown. The strict grader counts that as a miss.</p>
<p>For changed answers we show the first different output token, counting from one, and how far the first choice led the second in log probability. A smaller gap means a closer choice.</p>
{"".join(case(q, stats["cases"][q["id"]]) for q in rows)}
<p><a href="{PLAN}">Predictions</a> · <a href="{DATA}">Raw data</a> · <a href="stability.html">Earlier edit test</a> · <a href="crosscheck.html">Test the edit at both limits</a></p></section>
<section id="local"><h2>Try your own question</h2>
<p><a href="lectio.zip" download>Download the kit</a>. Run the first command on a local single-slot llama.cpp server with <code>--ctx-checkpoints 32</code>. Restart the same server with <code>--ctx-checkpoints 0</code> for the second.</p>
<pre>python -BS lectio.zip cache question.txt --allow-miss --json &gt; on.json
python -BS lectio.zip cache question.txt --allow-miss --json &gt; off.json
python -BS lectio.zip checkpoints on.json off.json</pre>
<p>The last command works offline. Run <code>python -BS lectio.zip checkpoints</code> without files to check this study.</p></section>""",
        css=".case td,.case th{text-align:left}.case td:nth-child(4){width:29%}",
    )
