# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read or collect a matched edit comparison."""

import json
import sys
from html import escape

import crosscheck as cx
import crosscheck_study as study
import forms
import ranking_cache
import trial
from lectio import check, ex
from show_lectio import document

PLAN = "https://github.com/amiriteorg/apostate/blob/bceb1693e25dc08a57f1ea137f247aefb3dc7aa0/research/dogma/lectio/CROSSCHECK.md"
DATA = "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-crosscheck/test"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/CROSSCHECK_RESULTS.md"
COLUMNS = ("kept", "loss", "gain", "miss")
LABELS = {
    "a": "Edit at A",
    "b": "Edit at B",
    "base": "Base A → B",
    "edit": "Edit A → B",
    "a_to_b": "Base A → edit B",
    "b_to_a": "Base B → edit A",
}


def counts(group):
    return [len(group[k]) for k in COLUMNS] + [
        len(set(group["miss"]) & set(group["changed"]))
    ]


def summary(stats):
    print(
        f"Crosscheck · {stats['eligible']} comparable · {len(stats['withheld'])} withheld"
    )
    print("                      Kept  Lost  Gained  Both wrong  Wrong but changed")
    for name, group in stats["comparisons"].items():
        kept, lost, gained, miss, diff = counts(group)
        print(f"{LABELS[name]:20} {kept:5} {lost:5} {gained:7} {miss:11} {diff:18}")
    print("Base correct at both settings ·", len(stats["comparisons"]["base"]["kept"]))
    for label, group in stats["overlap"].items():
        print(
            f"{label.title()} · both {len(group['both'])} · A only {len(group['only_a'])} · B only {len(group['only_b'])}"
        )


def run(args):
    seed = cx.SEED if args.seed is None else args.seed
    check(args.url is None or args.run, "Use --url with --run")
    if args.prompts:
        check(
            not (args.run or args.folder or args.html or args.json),
            "Use --prompts alone or with --seed",
        )
        sys.stdout.buffer.write(ex.encode(cx.prompts(cx.panel(seed))))
        return
    if args.run:
        check(
            args.folder and not (args.html or args.json),
            "Give --run a folder. Score it separately.",
        )
        client = ranking_cache.local_client(
            trial.local(args.url if args.url is not None else trial.URL)
        )
        print(cx.run_local(client, args.folder, args.run, seed))
        return
    check(args.folder or args.seed is None, "Choose a folder for a local sample")
    rows, stats = cx.local_report(args.folder, seed) if args.folder else study.verify()
    if args.html:
        output = page(rows, stats, local=bool(args.folder))
        with args.html.open("xb") as f:
            f.write(output)
    if args.json:
        print(json.dumps(stats))
    else:
        if not args.folder:
            print("A · 224 tokens    B · 223 tokens")
        summary(stats)


def case(q, stats):
    key = q["id"]
    number = q["case"].split("-")[-1]
    if key in stats["withheld"]:
        verdict = "withheld · " + stats["withheld"][key]
    else:

        def outcome(k):
            group = stats["comparisons"][k]
            mark = next(label for label in COLUMNS if key in group[label])
            return {"miss": "both wrong", "kept": "both right"}.get(mark, mark)

        a, b = outcome("a"), outcome("b")
        verdict = f"{a} at A and B" if a == b else f"A {a} · B {b}"
    body = []
    for cell in cx.CELLS:
        name, setting = cell.split("-")
        for order, r in zip(cx.ORDERS, q[cell], strict=True):
            status, _ = forms.grade(q, r)
            grade = "format" if status in ("unknown", "other") else status
            body.append(
                f"""<tr><th>{name.title()} {setting.upper()}</th><td>{order}</td><td><code>{escape(r["text"])}</code></td><td>{grade}</td></tr>"""
            )
    return f"""<details class="case" id="{key}"><summary>Loop {number} · {verdict}</summary>
<pre class="prompt">{escape(q["prompt"])}</pre>
<p>Expected number · <b>{q["expected"]}</b></p>
<table><thead><tr><th>Model</th><th>Order</th><th>Answer</th><th>Grade</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></details>"""


def local_finding(stats):
    groups = stats["comparisons"]
    loss = stats["overlap"]["loss"]
    common = len(groups["base"]["kept"])
    one = len(loss["only_a"]) + len(loss["only_b"])
    if not stats["eligible"]:
        finding = "No question had four complete, repeatable answers. The comparison is inconclusive."
    elif not common:
        finding = "The base never got the same question right at both settings. No question could show a loss at both."
    else:
        finding = f"Among the {stats['eligible']} comparable questions, the base answered <strong>{common}</strong> correctly at both settings. The edit lost <strong>{len(loss['both'])}</strong> of those at both settings."
    if one:
        finding += f" A loss appeared at just one setting on <strong>{one}</strong> {'question' if one == 1 else 'questions'}."
    if stats["eligible"] and not any(
        groups[k]["loss"] or groups[k]["gain"] for k in ("a", "b")
    ):
        finding = (
            "At each fixed setting, the edit changed <strong>zero grades</strong> on the comparable questions. "
            + finding
        )
    return finding


def page(rows, stats, *, local=False):
    title = "Does the same edit lose the same answers?"
    groups = stats["comparisons"]
    total = len(rows)

    def links(ids):
        return (
            " · ".join(
                f'<a href="#{key}">{key.split("-")[-1].split("/")[0]}</a>'
                for key in (q["id"] for q in rows if q["id"] in ids)
            )
            or "None"
        )

    def table(labels):
        body = ""
        flips = []
        changes = []
        for name in labels:
            group = groups[name]
            values = "".join(f"<td>{len(group[k])}</td>" for k in COLUMNS)
            body += f"<tr><th>{LABELS[name]}</th>{values}</tr>"
            if name not in ("a", "b"):
                for kind, word in (("loss", "lost"), ("gain", "gained")):
                    if group[kind]:
                        flips.append(f"{LABELS[name]} · {word} {links(group[kind])}")
            ids = set(group["miss"]) & set(group["changed"])
            if ids:
                changes.append(f"{LABELS[name]} · {links(ids)}")
        notes = (
            "<p>Different answers, both wrong</p>" + "<br>".join(changes)
            if changes
            else ""
        )
        if flips:
            notes = "<p>" + "<br>".join(flips) + "</p>" + notes
        return f"""<table class="counts"><thead><tr><th>Compare</th><th>Kept</th><th>Lost</th><th>Gained</th><th>Both wrong</th></tr></thead><tbody>{body}</tbody></table>{notes}"""

    overlap = ""
    for kind, label in (("loss", "Losses"), ("gain", "Gains")):
        group = stats["overlap"][kind]
        overlap += f"""<tr><th>{label}</th><td>{links(group["both"])}</td><td>{links(group["only_a"])}</td><td>{links(group["only_b"])}</td></tr>"""
    if local:
        finding = local_finding(stats)
        intro = "Local comparison. A and B are the two settings you supplied. The kit checks input hashes and reported reuse. Keep your own record of the weights and server flags."
        more = ""
    else:
        intro = "We asked Muse Glimmer 1.5 30B Ora to trace 24 new loops, with and without Iconoclast. We changed one server option. The batch limit was 224 tokens at A and 223 at B. Every request started fresh."
        finding = """At the same batch limit, the edit changed <strong>zero grades</strong>. Changing the limit alone flipped <a href="#pairs-121-python-7B/json">loop 7B</a> on both models. At 224 both answered 57. At 223 the base gave the correct terms as an unevaluated sum and the edit answered 61. Both failed."""
        finding += f" The base answered just {len(groups['base']['kept'])} questions correctly at both limits."
        more = f"""<section><h2>Check it yourself</h2>
<p>Each prompt had 228 tokens. The server processed 224 + 4 at A and 223 + 5 at B. We checked the logs and the adapter state in all eight runs.</p>
<p><a href="{PLAN}">Predictions</a> · <a href="{NOTES}">Findings</a> · <a href="{DATA}">Data</a> · <a href="checkpoints.html">Earlier test</a></p>
<p><a href="lectio.zip" download>Download the kit</a> and run <code>python -BS lectio.zip crosscheck</code> offline. See <a href="https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md#compare-an-edit-at-two-settings">how to test your model</a>.</p></section>"""
    return document(
        title,
        f"""<h1>{title}</h1>
<p>{intro}</p>
<p>{finding}</p>
<p>Only a correct base answer can be lost. Two questions share each array. These loops cannot establish general model quality.</p>
<nav><a href="#matched">Matched tests</a><a href="#controls">Controls</a><a href="#all">All replies</a></nav>
<section id="matched"><h2>Which questions changed grade?</h2>
<p>A loss means the base answered correctly and the edit missed. A gain is the reverse. Select a loop to check both orders.</p>
<table class="overlap"><thead><tr><th>Grade</th><th>Both</th><th>A only</th><th>B only</th></tr></thead><tbody>{overlap}</tbody></table>
<h2>Base compared with edit</h2>
{table(("a", "b"))}
</section>
<section id="controls"><h2>What changed without an edit?</h2>
<p>Read each model against itself as the setting moves from A to B.</p>{table(("base", "edit"))}
<details><summary>What if we mix settings?</summary>
<p>These two comparisons change the model and setting together. They cannot isolate the effect of the edit.</p>{table(("a_to_b", "b_to_a"))}</details></section>
<section id="all"><h2>All {total * 8} replies</h2>
<p>We require a JSON object with one integer named <code>answer</code>. A wrong number and a format error both fail. A cutoff or disagreement across orders removes the question from all six comparisons. Withheld · {len(stats["withheld"])} of {total}.</p>
{"".join(case(q, stats) for q in rows)}</section>{more}""",
        css=".case td{text-align:left;white-space:pre-wrap}.case table,.overlap{table-layout:fixed}.case th:nth-child(3){width:40%}.counts th:first-child{width:28%}td a{white-space:nowrap}",
    )
