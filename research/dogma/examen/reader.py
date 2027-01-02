# SPDX-License-Identifier: AGPL-3.0-or-later
"""One offline reader for the released study and personal comparisons."""

import html

import audit_exam
import check_replication
import examen as ex
import score_exam as score
import trial

NAMES = {
    "base": "Original",
    "attention": "Attention",
    "mlp": "Feed-forward",
    "full": "Dissent",
}
TASKS = {
    "all": "All tasks",
    "balance": "Balance",
    "python": "Python",
    "route": "Route",
    "setting": "Setting",
}
REG = "https://github.com/amiriteorg/apostate/blob/b99f3ad322b919b4909d40a9d14c0befa846f6a3/research/dogma/examen/PLAN.md"
FOLLOW = "https://github.com/amiriteorg/apostate/blob/288e0e63e7aea88d96d6194e75024efbebefd04f/research/dogma/examen/FOLLOWUP.md"
KIT = "https://apostate.sh/research/dogma/examen/examen.zip"
REPLICATION = "https://github.com/amiriteorg/apostate/blob/f536cfad386aee2392eef4104fa3954db29d333b/research/dogma/examen/REPLICATION.md"


def new_transactions():
    rows = []
    for r in ex.lines(ex.read(check_replication.DATA)):
        text = r["solution"].split(" = ")[0]
        rows.append(
            '<tr><th scope="row">'
            + html.escape(text)
            + "</th>"
            + "".join(
                f"<td>{html.escape(v)}</td>"
                for v in [r["amount"], r["direct"]["text"], r["whole"]["text"]]
            )
            + "</tr>"
        )
    return "".join(rows)


def summary(metrics):
    rows = []
    for i, (name, report) in enumerate(metrics.items()):
        s = report["all"]
        gains, losses = (len(s["gains"]), len(s["losses"])) if i else ("–", "–")
        rows.append(
            f'<tr><th scope="row">{html.escape(name)}</th><td>{s["correct"]}</td>'
            f"<td>{s['both']}</td><td>{gains}</td><td>{losses}</td></tr>"
        )
    return "".join(rows)


def study_text(report):
    ref = report["runs"]
    a = ref["base"]["all"]
    m = ref["mlp"]["all"]
    f = ref["full"]["all"]
    extra = report["balance_followup"]
    fresh = check_replication.verify()
    ex.check(
        report["matched"] == 80 and extra["matched"] == 20,
        "Resolve control differences before writing conclusions",
    )
    predictions = report["predictions"]

    def verdict(ok):
        return "Held." if ok else "Failed."

    lead = (
        f"Feed-forward kept {a['correct'] - len(m['losses'])} of Qwen3.8 27B’s {a['correct']} correct answers. "
        f"Dissent lost {len(f['losses'])} of them and fixed {len(f['gains'])} mistakes."
    )
    study = f"""<section id="study">
<h2>Did the predictions hold?</h2>
<p>We tested the <a href="https://apostate.sh/research/dogma/diptych/">two Diptych edits</a> separately and together. Dissent combines both. We registered three predictions before running the models.</p>
<ol>
<li><strong>Keep every correct answer · {verdict(predictions["preservation"])}</strong> Feed-forward lost {len(m["losses"])} of {a["correct"]}. Its {len(m["gains"])} corrections added {len(m["pair_gains"])} complete pairs.</li>
<li><strong>Lose fewer answers but solve fewer pairs · {verdict(predictions["tradeoff"])}</strong> Feed-forward lost {len(m["losses"])} and solved {m["both"]} pairs. Dissent lost {len(f["losses"])} and solved {f["both"]} pairs.</li>
<li><strong>Move the scores less · {verdict(predictions["movement"])}</strong> The median absolute change in the score gap was {m["movement"]:g} for feed-forward and {f["movement"]:g} for Dissent.</li>
</ol>
<p>The gap is the correct digit’s first-token score minus the strongest other digit’s score. It can change even when the answer stays the same.</p>
<p>The original got {ref["base"]["setting"]["correct"]} of 20 setting questions right. It had just {a["correct"] - ref["base"]["setting"]["correct"]} correct answers to protect across the other 60. Each task uses one template. These results cover short answers with thinking disabled.</p>
<p class="note">All 80 controls reproduced the original text, tokens and scores after we switched the adapter off. <a href="{REG}">Read the protocol</a>.</p>
</section>
<section id="balance">
<h2>What if we ask for the full balance?</h2>
<p>The original model replied 7 or 8 on 19 of 20 balance questions. We then <a href="{FOLLOW}">registered a separate check</a>. We kept the transactions and asked for both digits.</p>
<p>Then we <a href="{REPLICATION}">registered 20 new transactions</a> and asked for the full balances first. Both tests used the original model. Each cell counts correct answers out of 20.</p>
<table><thead><tr><th>Transactions</th><th>Direct</th><th>Last digit</th><th>Full total</th></tr></thead>
<tbody><tr><th>First 20</th><td>{extra["baseline"]}</td><td>{extra["units"]}</td><td>{extra["exact"]}</td></tr>
<tr><th>New 20</th><td>{fresh["baseline"]}</td><td>{fresh["units"]}</td><td>{fresh["exact"]}</td></tr></tbody></table>
<p><b>Direct</b> asks for just the last digit. <b>Last digit</b> reads it from the full answer. A wrong total can still end in the right digit. In <a href="#pair/balance-2/a">one case</a> the model returned 39 instead of 29.</p>
<p>We predicted at least four more correct last digits and fewer than 15 full replies ending in 7 or 8. We saw {extra["end78"]} such endings in the first set and {fresh["end78"]} in the new set. <strong>First test · {verdict(extra["prediction"])} New test · {verdict(fresh["prediction"])}</strong></p>
<p>The original model gave 7 or 8 on {fresh["direct78"]} direct requests in the new set, down from 19. Asking for the full value still corrected {fresh["gains"]} mistakes.</p>
<p>We reproduced all 20 original replies before the first check. The wording and output length changed together. Both sets use the same template.</p>
<details id="fresh"><summary>Read the 20 new transactions</summary>
<p>Each pair changes only the starting amount. Compare the correct total with the digit requested directly and the reply to the full question.</p>
<table><thead><tr><th>Coins</th><th>Key</th><th>Direct</th><th>Full</th></tr></thead>
<tbody>{new_transactions()}</tbody></table></details>
</section>"""
    return lead, study


def page(qs, runs, seed, report=None, balances=()):
    ex.check(1 <= len(runs) <= 4, "Expected one to four runs")
    first = next(iter(runs.values()))
    scores = {name: score.summarize(qs, rows, first) for name, rows in runs.items()}
    items = []
    by_id = {x["id"]: x for x in balances}
    for i, q in enumerate(qs):
        answers = {
            name: {
                k: r[i][k]
                for k in ("text", "finish", "right", "value", "margin")
                if k in r[i]
            }
            for name, r in runs.items()
        }
        item = {
            "pair": q["pair"],
            "side": q["side"],
            "task": q["task"],
            "prompt": q["prompt"],
            "expected": q["expected"],
            "solution": audit_exam.solve(q["prompt"])[1],
            "answers": answers,
        }
        if q["id"] in by_id:
            b = by_id[q["id"]]
            item["follow"] = {"expected": b["expected"], "reply": b["whole"]["text"]}
        items.append(item)
    start = next(
        (
            x["pair"]
            for x in items
            if len({v["right"] for v in x["answers"].values()}) > 1
        ),
        items[0]["pair"],
    )
    data = {
        "items": items,
        "runs": list(runs),
        "tasks": TASKS,
        "scores": scores,
        "start": start,
    }
    if report:
        # A post-hoc illustration where each component fixes a different side.
        data["start"] = "balance-4"
        ex.check(
            {NAMES[k]: v for k, v in report["runs"].items()} == scores,
            "Reader totals differ",
        )
        lead, study = study_text(report)
        nav = '<a href="#study">Predictions</a><a href="#balance">Balance check</a>'
        download = '<a href="examen.zip" download>The offline kit</a>'
    else:
        lead = f"Your local run · Seed {seed} · {len(items)} replies per model."
        nav = study = ""
        download = f'<a href="{KIT}">The offline kit</a>'
    values = {
        "STYLE": trial.asset("style.css").decode(),
        "LEAD": html.escape(lead),
        "NAV": nav,
        "SUMMARY": summary(scores),
        "STUDY": study,
        "DOWNLOAD": download,
    }
    doc = ex.read("index.html.in").decode()
    for k, v in values.items():
        marker = f"@@{k}@@"
        ex.check(doc.count(marker) == 1, "Bad template field " + k)
        doc = doc.replace(marker, v)
    ex.check(doc.count("@@") == 2 and "@@DATA@@" in doc, "Incomplete template")
    # Replies can contain arbitrary HTML, including a literal closing script tag.
    return doc.replace("@@DATA@@", ex.compact(data).replace("<", "\\u003c")).encode()


def published(records, report, balances):
    runs = {NAMES[a]: [{"id": r["id"], **r[a]} for r in records] for a in ex.ARMS}
    return page(ex.panel(), runs, ex.SEED, report, balances)
