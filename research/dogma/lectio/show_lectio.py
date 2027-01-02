# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader from recorded or user-supplied responses."""

import html
import re

import lectio as l
import run_lectio as cli
import score_lectio as score
from lectio import check, ex

NAMES = {
    "base": "Original",
    "dissent": "Dissent",
    "muse": "Muse",
    "iconoclast": "Iconoclast",
    "off": "Off again",
    "reference": "Reference",
    "trial": "Trial",
    "reply": "SmolLM2",
    "ora": "Ora",
    "gsq": "GSQ",
    "gemma": "Gemma",
}
REG = "https://github.com/amiriteorg/apostate/blob/39ca3d0dd3d092b65dfa2605c85f2bed6abceb4a/research/dogma/lectio/PLAN.md"
KIT = "https://apostate.sh/research/dogma/lectio/lectio.zip"


def summary(first, arms):
    names = ["Request", *(NAMES[a] for a in arms)]
    if len(arms) == 2:
        names.append("Net")
    out = (
        "<thead><tr>"
        + "".join(f"<th>{name}</th>" for name in names)
        + "</tr></thead><tbody>"
    )
    for k in score.METRICS:
        v = first[k]
        values = [str(v[a]["correct"]) for a in arms]
        if len(arms) == 2:
            values.append(f"{v['net']:+d}" if v["net"] else "0")
        out += (
            f'<tr><th scope="row">{k.title()}</th>'
            + "".join(f"<td>{x}</td>" for x in values)
            + "</tr>"
        )
    return out + "</tbody>"


def study_text(report):
    samples = list(report["samples"].values())
    predictions = report["predictions"]
    if predictions is None:
        return (
            "Replay mismatch. Interpret these scores with caution.",
            f'<section id="study"><h2>Results withheld</h2><p>{report["matched"]} of 40 controls matched. See the <a href="{REG}">registered checks</a>.</p></section>',
        )

    def verdict(key):
        return "Held" if predictions[key] else "Failed"

    first, second = samples
    (case,) = [
        q
        for q in ex.lines(l.read("results.jsonl"))
        if q["id"] == "balance-9-a" and q["reading"] == "whole"
    ]
    delta = [
        v["last"]["base"]["correct"] - v["units"]["base"]["correct"] for v in samples
    ]
    lead = (
        f"On the first 20 transactions, Qwen3.8 27B answered {first['units']['base']['correct']} correctly with “units” and {first['last']['base']['correct']} with “last”. "
        f"On the second 20 it answered {second['units']['base']['correct']} and {second['last']['base']['correct']} correctly."
    )
    study = f"""<section id="study">
<h2>Did the predictions hold?</h2>
<p>We tested the same transactions on Qwen3.8 27B with <a href="https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA">Dissent</a> off and on. We <a href="{REG}">registered the predictions</a> after <a href="https://apostate.sh/research/dogma/examen/">Examen</a> and before collecting new replies.</p>
<ol>
<li><strong>{verdict("wording")} · One word.</strong> We expected at least four more correct answers with “last” on each sample of the original model. The changes were {delta[0]:+d} and {delta[1]:+d}.</li>
<li><strong>{verdict("sensitivity")} · Effect of the edit.</strong> We expected Dissent’s net gain on Units to exceed its gain on Last by at least three in each sample. The differences were {first["difference"]:+d} and {second["difference"]:+d}.</li>
<li><strong>{verdict("arithmetic")} · Full totals.</strong> We expected at least 18 exact answers per sample from Dissent and a correct reply to <a href="#case/1701/10A/whole">the 78-coin question</a>. Dissent got {first["exact"]["dissent"]["correct"]} and {second["exact"]["dissent"]["correct"]} exact answers. It {"solved" if case["dissent"]["exact"] else "missed"} that question.</li>
</ol>
<p>Equal scores can hide different mistakes. In sample 1701, compare <a href="#case/1701/3A/whole">pair 3A</a> and <a href="#case/1701/9A/whole">pair 9A</a>. Then try <a href="#case/1702/1A/last">pair 1A in sample 1702</a> and switch between Units and Last.</p>
<p>Units and Last differ by one input token. The full request changes four tokens and asks for an extra digit. The two sets share one template and the same checkpoint. This tests how wording affects a score. It cannot establish general arithmetic ability or explain how the model works internally.</p>
<p class="note">We reused 100 answers from Examen and collected 140 new answers. All 40 additional replays matched the published tokens, positions, text and scores exactly.</p>
</section>"""
    return lead, study


def sample(rows, arms):
    stats = score.measure(rows, arms)
    items = {}
    for q in rows:
        key = q["id"]
        a, b, c, d = map(int, re.findall(r"\d+", q["prompt"]))
        item = items.setdefault(
            key, {"id": key, "math": f"{a} − {b} + {c} − {d} = {q['amount']}"}
        )
        entry = item[q["reading"]] = {"prompt": q["prompt"], "expected": q["expected"]}
        if "off" in q:
            entry["off"] = {k: q["off"][k] for k in ("text", "finish")}
        for arm in arms:
            entry[arm] = {
                k: q[arm][k]
                for k in (
                    "text",
                    "finish",
                    "right",
                    "valid",
                    "exact",
                    "reused",
                    "digits",
                )
                if k in q[arm]
            }
    values = list(items.values())
    start = next(
        (
            i
            for i, x in enumerate(values)
            if any(x["units"][a]["right"] != x["last"][a]["right"] for a in arms)
        ),
        0,
    )
    notes = [
        f"{NAMES[a]} · {rows[0][a]['model']}" for a in arms if rows[0][a].get("model")
    ]
    notes.extend(
        f"{NAMES[a]} · {note}" for a in arms if (note := cli.format_note(rows, a))
    )
    return {"stats": stats, "items": values, "start": start, "notes": notes}


def page(records, arms, report=None, *, muse=None):
    seeds = list(dict.fromkeys(r["seed"] for r in records))
    samples = {
        str(s): sample([r for r in records if r["seed"] == s], arms) for s in seeds
    }
    data = {"samples": samples, "arms": arms, "names": NAMES}
    if report:
        check(
            {k: v["stats"] for k, v in samples.items()} == report["samples"],
            "Reader and scorer disagree",
        )
        lead, study = study_text(report)
        link = '<a href="#study">Predictions</a><a href="muse.html">Muse 30B</a><a href="budget.html">Answer limits</a><a href="forms.html">Plain or JSON?</a><a href="pairs.html">Paired questions</a><a href="retention.html">What the edit kept</a><a href="replication.html">Replication</a><a href="position.html">Fact order</a><a href="wording.html">Wording</a><a href="ranking.html">One list or three questions?</a><a href="stability.html">Edit or cache?</a><a href="checkpoints.html">Prompt splits</a><a href="crosscheck.html">Two batch limits</a>'
        download = '<a href="lectio.zip" download>The offline kit</a>'
    elif muse is not None:
        check(samples["101"]["stats"] == muse["scores"], "Wrong Muse scores")
        lead = "Muse Glimmer 1.5 30B with Iconoclast off and on. Both runs scored zero exact balances. The edited model got three more final digits right."
        link = '<a href="budget.html">Try 64 tokens</a><a href="forms.html">Plain or JSON?</a><a href="#pilot">Method</a><a href="index.html">Qwen 27B</a>'
        study = f"""<section id="pilot">
<h2>A separate test on Muse</h2>
<p>Look at <a href="#case/101/4A/whole">48 coins</a>, <a href="#case/101/5A/whole">60 coins</a> and <a href="#case/101/7B/whole">40 coins</a>. Each time, the original ran out of tokens. With Iconoclast, the replies were 38, 70 and 00. All three earned credit for the final digit. All three totals were wrong.</p>
<p>We ran the 2.5-bit Ora version of Muse in llama.cpp, then enabled <a href="https://huggingface.co/Apostate-Research/Iconoclast-30B">Iconoclast</a> and finally switched it off. All three runs used the same answer prefix, greedy decoding and an eight-token limit.</p>
<p>After switch-off, {muse["matched"]} of 60 replies matched the first run, including the stop reason and token count. Open Recorded replies on any question to see all three responses.</p>
<p>This exploratory run uses seed 101. It has different questions, weights, precision and software from the registered Qwen study. Read each comparison on its own.</p></section>"""
        download = '<a href="lectio.zip" download>The offline kit</a>'
    else:
        lead = f"Your run · Seed {seeds[0]} · Three requests per transaction."
        link = study = ""
        download = f'<a href="{KIT}">The offline kit</a>'
    fields = {
        "STYLE": cli.asset("style.css").decode(),
        "LEAD": html.escape(lead),
        "STUDYLINK": link,
        "TOTALS": summary(next(iter(samples.values()))["stats"], arms),
        "STUDY": study,
        "DOWNLOAD": download,
    }
    doc = l.read("index.html.in").decode()
    for k, v in fields.items():
        marker = f"@@{k}@@"
        check(doc.count(marker) == 1, "Bad template field " + k)
        doc = doc.replace(marker, v)
    check(doc.count("@@") == 2 and "@@DATA@@" in doc, "Incomplete template")
    if muse is not None:
        doc = doc.replace("viewer/lectio/test", "viewer/lectio-muse/test").replace(
            "<title>Lectio ·", "<title>Lectio · Muse 30B ·"
        )
    return doc.replace("@@DATA@@", ex.compact(data).replace("<", "\\u003c")).encode()


def case_block(anchor, title, group, arms, label, grade):
    """Keep the original prompt text, raw replies and optional replay together."""
    stem = group[0]["prompt"].rsplit("\n", 1)[0]
    parts = [
        (
            f'<details class="case" id="{anchor}"><summary>{title}</summary>'
            f'<p><a href="#{anchor}">Link to this case</a></p><pre>{html.escape(stem)}</pre>'
        )
    ]
    for q in group:
        instruction = q["prompt"].rsplit("\n", 1)[1]
        parts.append(f"<h4>{label(q)}</h4><p>{html.escape(instruction)}</p>")
        for a in arms:
            reply = q[a]
            status, description = grade(q, reply)
            count = f" · {reply['tokens']} tokens" if "tokens" in reply else ""
            parts.append(
                f'<div class="{status}"><b>{NAMES[a]}</b> · {description}{count}'
                f"<pre><span>{html.escape(reply['text']) or '(empty)'}</span></pre></div>"
            )
    if "off" in group[0]:
        parts.append("<details><summary>After switching off Iconoclast</summary>")
        for q in group:
            reply = q["off"]
            parts.append(
                f"<p>{label(q)} · {reply['finish']} · {reply['tokens']} tokens</p>"
                f"<pre><span>{html.escape(reply['text']) or '(empty)'}</span></pre>"
            )
        parts.append("</details>")
    return "".join(parts) + "</details>"


def document(title, body, *, css=""):
    shell = l.read("index.html.in").decode()
    header = shell.split("<title>", 1)[0]
    brand = shell.split("<header>", 1)[1].split("</header>", 1)[0]
    footer = shell.split("<footer>", 1)[1].split("</footer>", 1)[0]
    return f"""{header}<title>Lectio · {title} · Apostate Research</title>
<style>
{cli.asset("style.css").decode()}{css}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
nav{{display:flex;flex-wrap:wrap;gap:.3em 1em}}
td,th{{text-align:right;padding:.35rem .1rem;border-bottom:1px solid var(--line)}}
th:first-child{{text-align:left}}tbody tr:first-child th{{padding-top:1rem}}
th[colspan]{{text-align:center}}
li{{margin:.6em 0}}h4{{margin-bottom:0}}.case{{border-bottom:1px solid var(--line);padding-bottom:.65em}}
.case div{{border-left:2px solid var(--red);padding-left:.7em}}.case .right{{border-color:var(--ink)}}
.case pre{{margin:.35em 0 1em}}.case:target summary{{color:var(--red)}}
@media(max-width:440px){{table{{font-size:.84rem}}}}
</style><body><header>{brand}</header>
<main>{body}</main>
<footer>{footer}</footer>
<script>
function locate(){{
  const item=document.getElementById(location.hash.slice(1));
  if(item && item.matches("details.case")){{item.open=true;item.scrollIntoView()}}
}}
addEventListener("hashchange",locate);locate()
</script></body></html>""".encode()
