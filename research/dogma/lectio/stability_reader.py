# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · inspect the matched comparisons and every observation offline."""

from html import escape

import stability
from show_lectio import NAMES, document

PLAN = "https://github.com/amiriteorg/apostate/blob/ea718e21c9a6c855bb810272bfd404b46d4c3b4a/research/dogma/lectio/STABILITY.md"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/STABILITY_RESULTS.md"
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-stability/test"


def label(q):
    if q["form"] == "list":
        return "Race 12 · " + (
            "first and second" if "-top/" in q["id"] else "third and fourth"
        )
    _, seed, task, number = q["id"].split("-")
    name = "Loop" if task == "python" else "Race"
    form = "JSON" if q["form"] == "json" else "plain"
    return f"{seed} · {name} {number.split('/')[0]} · {form}"


def summary(stats):
    print("Stability · 10 previous grade changes · two race controls · 144 replies")
    for mode, keys in stats["repeated"].items():
        print(f"{mode.capitalize()} · {len(keys)}/10 changes repeated")
    print(f"Race controls reproduced · {sum(stats['controls'].values())}/2")
    for key, case in stats["cases"].items():
        if case["varied"]:
            print(key, "reply varied on", ", ".join(NAMES[a] for a in case["varied"]))


def compare(rows, stats):
    summary(stats)
    print("Base vs edit · matched columns first")
    print(f"{'Question':31} {'Fresh':10} {'Cached':10} {'Fresh/cache':13} Cache/fresh")
    for q in rows:
        result = stats["cases"][q["id"]]
        for name, g in [(label(q), result)] + (
            [("  Fifth bib", result["fifth"])] if "fifth" in result else []
        ):
            print(
                f"{name:31} {g['fresh']:10} {g['cached']:10} {g['fresh_cached']:13} {g['cached_fresh']}"
            )


def raw(q, result):
    parts = []
    expected = q["expected"]
    if q["form"] == "json":
        expected = '{"answer": ' + expected + "}"
    for arm in stability.ARMS:
        lines = []
        for r in q[arm]:
            grade = "right" if stability.grade(q, r) else "wrong"
            lines.append(
                f"<tr><td>{r['direction']}</td><td>{r['cached']}</td>"
                f"<td><code>{escape(r['text'])}</code></td><td>{grade}</td><td>{r['finish']} · {r['tokens']}</td></tr>"
            )
        parts.append(f"""<table><caption>{NAMES[arm]} · {q[arm][0]["input"]} input tokens</caption>
<thead><tr><th>Pass</th><th>Reused</th><th>Reply</th><th>Grade</th><th>End · tokens</th></tr></thead>
<tbody>{"".join(lines)}</tbody></table>""")
    varied = ", ".join(NAMES[a] for a in result["varied"])
    variation = (
        f"Output varied on {varied}." if varied else "Each model repeated its answer."
    )
    return f"""<details class="case" id="{q["id"]}"><summary>{label(q)}</summary>
<pre class="prompt">{escape(q["prompt"])}</pre>
<p>Expected <code>{escape(expected)}</code>. {variation}</p>
<p>Base → edit with fresh prompts · {result["fresh"]}. With reuse · {result["cached"]}.</p>
<p>Mixing conditions · fresh base vs cached edit · {result["fresh_cached"]}. Cached base vs fresh edit · {result["cached_fresh"]}.</p>
{"".join(parts)}</details>"""


def page(rows, stats):
    title = "Did the edit change the answer?"
    records = stats["cases"]
    fresh, cached = (len(stats["repeated"][m]) for m in ("fresh", "cached"))
    lines, controls = [], []
    for q in rows:
        result = records[q["id"]]
        link = f'<a href="#{q["id"]}">{label(q)}</a>'
        if q["form"] == "list":
            p = result["fifth"]
            reproduced = "matched" if stats["controls"][q["id"]] else "differed from"
            controls.append(f"""<p>{link} · The unedited answers {reproduced} the earlier test.</p>
<table><thead><tr><th>Scored</th><th>Fresh</th><th>Cached</th><th>Fresh to cached</th><th>Cached to fresh</th></tr></thead>
<tbody><tr><th>List</th><td>{result["fresh"]}</td><td>{result["cached"]}</td><td>{result["fresh_cached"]}</td><td>{result["cached_fresh"]}</td></tr>
<tr><th>Fifth</th><td>{p["fresh"]}</td><td>{p["cached"]}</td><td>{p["fresh_cached"]}</td><td>{p["cached_fresh"]}</td></tr></tbody></table>""")
        else:
            lines.append(
                f"<tr><th>{link}</th><td>{q['previous']}</td><td>{result['fresh']}</td><td>{result['cached']}</td></tr>"
            )
    return document(
        title,
        f"""<h1>{title}</h1>
<p>We replayed every question where adding Iconoclast to Muse Glimmer 1.5 30B changed a grade. Seven answers had become wrong. Three had become right.</p>
<p><strong>{fresh}/10 changes repeated with fresh prompts. {cached}/10 repeated with prompt reuse.</strong></p>
<p>Reuse hid two losses. On <a href="#retention-111-python-2A/json">one loop</a> the right answer was 42. On <a href="#retention-112-python-5B/plain">the other</a> it was 61. The edit always answered 62 and 60. With reuse on, the base made those same mistakes.</p>
<p>Fresh means the server processed every input token. Cached means it reused work from the previous request. We selected questions whose grades had changed, so these counts only describe those cases.</p>
<nav><a href="#changes">Ten questions</a><a href="#controls">Race controls</a><a href="#answers">All replies</a><a href="#run">Try it</a></nav>
<section id="changes"><h2>Which changes held up?</h2>
<p>Each column compares the base with the edit under the same cache setting. Select a question to see every reply.</p>
<table class="outcomes"><thead><tr><th>Question</th><th>Prior</th><th>Fresh</th><th>Cached</th></tr></thead>
<tbody>{"".join(lines)}</tbody></table>
<p>Loss means only the base got it right. Gain means only the edit did. Kept means both were right. Miss means both were wrong. Unstable means the same condition produced conflicting grades.</p></section>
<section id="controls"><h2>What happens if we mix settings?</h2>
<p>These two extra questions describe the same race. The order and wording of two facts change. We checked the fifth bib separately because it changed in an earlier run even when both lists were wrong. The last two columns mix settings, with the base first and the edit second.</p>
{"".join(controls)}
<p><a href="ranking.html#cache">Earlier test</a> · <a href="{PLAN}">Predictions</a> · <a href="{NOTES}">Results and limits</a> · <a href="{DATA}">Data</a></p></section>
<p>Next · <a href="checkpoints.html">Can splitting a fresh prompt change the answer?</a></p>
<section id="answers"><h2>All 144 replies</h2>
<p>We ran Muse first and Iconoclast second. In a new process we reversed the models and the questions. Each model saw each prompt four times fresh and twice with reuse. Zero reused tokens means the server processed the entire prompt.</p>
{"".join(raw(q, records[q["id"]]) for q in rows)}</section>
<section id="run"><h2>Try it locally</h2>
<p><a href="lectio.zip" download>Download the kit</a>. Run the first command on the base, the second on the edit. Use the same question, tokenizer and template on one local llama.cpp slot. Replace 42 with the expected text.</p>
<pre>python -BS lectio.zip cache question.txt --json &gt; base.json
python -BS lectio.zip cache question.txt --json &gt; edit.json
python -BS lectio.zip cache-diff base.json edit.json --expect 42 --check</pre>
<p>The last command works offline. A repeated loss requires a correct baseline and a wrong trial with both cache settings. This local test uses exact text after trimming outer whitespace. The study also checks integer and JSON structure.</p></section>""",
        css="caption,.case td,.case th{text-align:left}caption{margin-top:1em}.case td:nth-child(3){width:34%}",
    )
