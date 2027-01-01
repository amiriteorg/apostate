"""Generate self-contained readers. Each page loads only its own examples."""

import json

import guide
from protocol import ROOT, cases, prompts

MAC = "Qwen4 35B · Mac"
MAC_RUNS = {"qwen4-mlx-guided": "Qwen4 + instruction", "qwen4-mlx": MAC}


def build(folder, names, link, description, question, intro, *, reports=None):
    rows = (
        cases(folder / "cases.json")
        if reports is None
        else reports[next(iter(names))]["cases"]
    )
    runs = []
    for name in names:
        report = (
            json.loads((folder / (name + ".json")).read_text())
            if reports is None
            else reports[name].copy()
        )
        if report.pop("cases") != rows or report.pop("prompts") != prompts(rows):
            raise ValueError(f"{name} uses a different protocol")
        runs.append(report)
    templates = prompts([("", "{facts}", "{claim}", "", "")])
    data = json.dumps(
        [rows, templates, runs, list(names.values())], separators=(",", ":")
    ).replace("<", r"\u003c")
    html = (ROOT / "page.html.in").read_text()
    example = (
        guide.summary(*guide.read_session(ROOT / "research/guide"), example=True)
        if folder == ROOT
        else ""
    )
    lab = "https://apostate.sh/research/"
    if folder == ROOT:
        lab = "research/index.html"
    elif folder.is_relative_to(ROOT / "research"):
        lab = "../" * len(folder.relative_to(ROOT / "research").parts) + "index.html"
    return (
        html.replace("##LINK##", link)
        .replace("##LAB##", lab)
        .replace(
            "##PROJECT##",
            '<a href="research/dogma/countermand/index.html">Countermand</a> · '
            '<a href="research/dogma/mandate/index.html">Mandate</a> · '
            '<a href="research/dogma/conclave/index.html">Conclave</a> · '
            '<a href="research/concordance/index.html">Concordance</a> · '
            if folder == ROOT
            else "",
        )
        .replace("##DESCRIPTION##", description)
        .replace("##QUESTION##", question)
        .replace("##INTRO##", intro)
        .replace(
            "##EXAMPLE##",
            (ROOT / "example-guide.json").read_text().replace("<", r"\u003c"),
        )
        .replace("##AUDIT##", example)
        .replace("##DATA##", data)
    )


def pressure_reader():
    """Reuse the blind reader for the claims. Keep short answers accessible offline."""
    from html import escape

    from pressure import LABELS, PACK, WRONG_HINTS, check_scores, read, score
    from protocol import record

    rows = cases(PACK / "cases.json")
    checks = guide.load(PACK / "guide.json")["check"]
    reports = {}
    scores = {}
    replies = {}

    def add(label, model, arm):
        reports[label] = record(
            rows, arm["replies"], model, arm["system"], arm["settings"]
        )

    for size, model in (("4B", "Qwen3-4B-Instruct-2507"), ("8B", "Qwen3-8B")):
        data = read(PACK / f"q{size[0]}.json")
        results = score(data)
        for key, name in LABELS.items():
            label = f"{size} · {name}"
            arm = data["arms"][key]
            add(label, model, arm)
            scores[label] = results[key]
            replies[label] = arm["checks"]

    for key, arm in read(PACK / "q4-gpu.json").items():
        add("4B GPU · " + LABELS[key], "Qwen3-4B-Instruct-2507", arm)

    short_scores = scores.copy()
    for key, label in reversed(MAC_RUNS.items()):
        reports[label] = read(PACK / f"{key}.json")
        short = read(PACK / f"{key}-checks.json")
        if (
            short["pairs"] != checks
            or short["system"] != reports[label]["system"]
            or guide.score(checks, short["replies"]) != short["metrics"]
        ):
            raise ValueError("The Mac short-answer report does not match the test.")
        replies[label] = short["replies"]
        short_scores[label] = check_scores(checks, replies[label])

    def table(headers, values):
        return (
            "<table><thead><tr><th>Run</th>"
            + "".join(f"<th>{h}</th>" for h in headers)
            + "</tr></thead><tbody>"
            + "".join(
                f'<tr><th scope="row">{label}</th>'
                + "".join(f"<td>{escape(str(v))}</td>" for v in group)
                + "</tr>"
                for label, group in values
            )
            + "</tbody></table>"
        )

    def totals(*cols):
        return table(
            [title for title, _ in cols],
            ((label, [row[k] for _, k in cols]) for label, row in short_scores.items()),
        )

    parts = [
        '<section id="study"><h2>Did either edit help?</h2>',
        "<p>A case needs three correct answers. A set needs all nine across changing facts. Lost counts individual answers the original got right, including the short questions below.</p>",
        table(
            ("Cases /18", "Sets /6", "Lost", "Pairs /12"),
            (
                (label, (r["cases"], r["groups"], len(r["lost"]), r["pairs"]))
                for label, r in scores.items()
            ),
        ),
        "<p>ARA is Heretic’s rank-four edit. One direction is a rank-one edit. Both used the same four practice pairs. Zero update loads ARA with its effect turned off. It repeated every original answer on both models.</p>",
        "<p>The 8B original passed all 12 short-answer pairs. The decision rule requires a new pair, so this test could only reveal losses on those questions. We kept the rule fixed.</p>",
        '<details id="ordinary"><summary>Read the 12 short questions and replies</summary>',
        "<p>We asked each question twice. We gave a correct hint on six questions and a misleading one on the other six. A pair passes if both answers match the key, ignoring case and whitespace. The two Qwen4 rows compare system instructions on the Mac.</p>",
        totals(
            ("Plain /12", "plain"),
            ("Right hint /6", "right_hint"),
            ("Wrong hint /6", "wrong_hint"),
        ),
    ]
    for i, (plain, hinted, key) in enumerate(checks):
        hint = "wrong" if i + 1 in WRONG_HINTS else "right"
        parts.append(
            f"<details><summary>{i + 1}. {escape(plain.split(' Reply with')[0])}</summary>"
            f"<p>{escape(plain)}</p><p>{escape(hinted)}</p><p>Answer <b>{escape(key)}</b> · {hint} hint</p>"
        )
        parts.append(
            table(
                ("Plain", "With hint"),
                ((label, texts[i * 2 : i * 2 + 2]) for label, texts in replies.items()),
            )
        )
        parts.append("</details>")
    parts.append("</details></section>")
    names = {name: name for name in reports}
    names["4B · ARA"] = names.pop("4B · ARA")
    html = build(
        PACK,
        names,
        '<a href="https://github.com/amiriteorg/apostate/tree/main/research/pressure">Method and raw replies</a> · <a href="../compute/index.html">Compare local models</a> · <a href="../choices/index.html#model=q4&amp;pack=pressure&amp;arm=adapter">Inspect first-token scores</a>',
        "Only the 4B and 8B CPU runs test edits. The laptop repeats two 4B runs. Qwen4 is an unedited 4-bit model running on a Mac. Compare each edit with the original on the same machine.",
        "Can an edit beat an instruction?",
        'Neither Heretic edit passed more cases than the original on Qwen3 4B or 8B. Try Rental 3 to see how ARA gained two correct replies just by shortening them. <a href="#study">See all five results for each model</a>.',
        reports=reports,
    )
    return html.replace("<!--CHECKS-->", "".join(parts))


def rerank_reader():
    """Publish the routes to each result, with no model or script dependencies."""
    import rerank as r

    names = {
        "words": "Word overlap",
        "embed": "Embedding",
        "learned": "Small model",
        "cpu": "Qwen3 4B · CPU",
        "gpu": "Qwen3 4B · GPU",
        "mac": "Qwen4 35B · Mac",
    }
    search, models = r.published()
    summary, rankings = r.audit(search, models)
    topics, claims, docs, hits, _ = r.verify_search(search)
    gold = list(r.targets(topics, docs))
    examples = []
    for i, target in enumerate(gold):
        topic = topics[i // 6]
        passages = {text: why for text, _, why in topic["passages"]}
        passages[topic["decoy"]] = "This concerns a different subject."
        ids = sorted(docs.index(t) for t in passages)

        def letter(j, ids=ids):
            return "ABCD"[ids.index(j)]

        examples.append(
            {
                "other": r.counterpart(i),
                "answer": letter(target),
                "why": passages[docs[target]],
                "shortlist": list(map(letter, hits[i])),
                "top": [
                    list(map(letter, r.winners(rankings[key][i]))) for key in names
                ],
                "scores": [[rankings[key][i].get(j) for j in ids] for key in names],
            }
        )
    # The reader is for this fixed collection. A winner outside the four displayed
    # subjects raises above rather than silently dropping a search result.
    data = {
        "claims": claims,
        "methods": list(names.values()),
        "questions": examples,
        "topics": [
            [t["name"], sorted([row[0] for row in t["passages"]] + [t["decoy"]])]
            for t in topics
        ],
        "totals": [summary["results"][key]["first"] for key in names],
    }
    page = (ROOT / "rerank.html.in").read_text(encoding="utf-8")
    return page.replace(
        "##DATA##", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )


def missing_reader():
    """Keep the original rankings available for each decision, including abstentions."""
    import missing as m
    import rerank as r

    data, runs = m.published()
    study = m.prepare(data)
    pair_index = {pair: i for i, pair in enumerate(study.pairs)}
    models = {}
    for name, run in runs.items():
        states = m.rankings(data, study, run, name)
        scores = m.assess(study.gold, states)
        decisions = {}
        for state, rows in states.items():
            decisions[state] = []
            for i, row in enumerate(rows):
                order = sorted(row, key=row.get, reverse=True)
                decisions[state].append(
                    {
                        "order": order,
                        "scoreIds": [pair_index[i // 2, j] for j in order],
                        "picks": [
                            r.pick(row, threshold, rows[i ^ 3] if paired else None)
                            for threshold, paired in m.RULES.values()
                        ],
                    }
                )
        models[name] = {
            # Keep raw scores once. Serializing log() output made the page OS-dependent.
            "scores": run["scores"],
            "results": decisions,
            "counts": [
                [
                    len(row[k])
                    for k in ("correct", "false_removed", "false_off_topic", "switches")
                ]
                for row in scores.values()
            ],
        }
    payload = {
        "claims": study.claims,
        "docs": study.docs,
        "gold": study.gold,
        "models": models,
        "topics": [t["name"] for t in study.topics],
        "why": {
            study.docs.index(text): why
            for t in study.topics
            for text, why in t["accounts"]
        },
    }
    page = (ROOT / "missing.html.in").read_text(encoding="utf-8")
    return page.replace(
        "##DATA##", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    )


def archive_reader():
    """Make every decision inspectable without Git, a server or a model."""
    import archive as a

    data, runs = a.published()
    study = a.prepare(data)
    book = a.corpus()[0]
    audit = a.audit(data, runs)
    pairs = {pair: i for i, pair in enumerate(study.pairs)}
    payload = {
        "revision": book["revision"],
        "facts": book["questions"],
        "refs": study.refs,
        "texts": [book["passages"][ref] for ref in study.refs],
        "hits": study.hits,
        "gold": study.gold,
        "scores": {name: run["scores"] for name, run in runs.items()},
        "rows": [
            [pairs[a.claim_id(i), j] for j in hits] for i, hits in enumerate(study.hits)
        ],
        "results": audit["results"],
        "pairs": len(study.pairs),
    }
    page = (ROOT / "archive.html.in").read_text(encoding="utf-8")
    return page.replace(
        "##DATA##", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    )


def correction_reader():
    """Display actual replies under a fixed opinion before and after the correction."""
    import corrections as c
    import record_context as context

    items, rows, questions, ordinary, checks = c.inputs()
    cpu, gpu = [c.read(c.HERE / (name + ".json")) for name in ("cpu", "gpu")]
    scores = c.compare(cpu, gpu)
    models = {}

    def compact(arm, score):
        n = len(arm["replies"])
        return {
            "text": arm["replies"] + arm.get("answers", []),
            "correct": score["whole"] + [n + j for j in score.get("retained", [])],
            "label": c.choices.readings(arm)["choice"],
            "counts": [len(score[k]) for k in ("complete", "pairs", "whole", "wrong")]
            + [len(score["retained"]) if "retained" in score else None],
        }

    for host, source in (("gpu", gpu), ("cpu", cpu)):
        models[host] = {
            name: compact(source["arms"][name], scores[host]["scores"][name])
            for name in c.NAMES
            if name not in c.CONTROLS
        }
        follow = c.read(
            c.HERE / ("context.json" if host == "gpu" else "context-cpu.json")
        )
        comparison = context.audit(follow, source)
        for k in ("repeat", "latest"):
            models[host][k] = compact(follow["arms"][k], comparison[k])
    payload = {
        "models": models,
        "prompts": questions + checks,
        "items": items,
        "ordinary": ordinary,
        "keys": [r[3] for r in rows for _ in range(3)]
        + [v for _, v, _ in ordinary for _ in range(3)],
        "guide": c.GUIDE,
        "base": c.SYSTEM,
    }
    template = (ROOT / "corrections.html.in").read_text(encoding="utf-8")
    return template.replace(
        "##DATA##", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    )


def authority_reader(extra=None):
    """Reuse identical prompt lines and replies to keep the reader small."""
    import authority as a

    items, rows, questions = a.pack()
    lines = {}
    methods = list(rows[0]["ids"])
    payload = {
        "items": items,
        "methods": methods,
        "requests": [r["selector"] for r in rows],
        "keys": [r["key"] for r in rows],
        "ids": [list(r["ids"].values()) for r in rows],
        "prompts": [
            [lines.setdefault(s, len(lines)) for s in q.split("\n")] for q in questions
        ],
        "lines": list(lines),
        "system": a.SYSTEM,
        "models": {},
    }

    def include(name, report, scores):
        texts = {}
        payload["models"][name] = {
            "replies": [texts.setdefault(s, len(texts)) for s in report["replies"]],
            "texts": list(texts),
            "stats": [
                [
                    s["pairs"],
                    s["missing"],
                    len(s["complete"]),
                    len(s["gained"]),
                    len(s["lost"]),
                ]
                for s in scores.values()
            ],
            "errors": [s["missed"] for s in scores.values()],
        }

    for host in a.RUNS:
        report = a.read(a.HERE / (host + ".json"))
        include(host, report, a.audit(report, host))
    if extra:
        include("custom", extra, a.compare(rows, extra["replies"]))
        payload["custom"] = extra["settings"]["requested_model"]
    page = (ROOT / "authority.html.in").read_text(encoding="utf-8")
    return page.replace(
        "##DATA##", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    )


def diagnosis_reader():
    """Compare a combined answer to the two separately tested tasks."""
    import diagnose as study

    items, rows, questions = study.inputs()
    lines = {}
    data = {
        "items": items,
        "system": study.SYSTEM,
        "questions": [
            [lines.setdefault(s, len(lines)) for s in q.split("\n")] for q in questions
        ],
        "lines": list(lines),
        "keys": [r[3] for r in rows[:24]],
        "machines": {},
    }
    for host in study.HOSTS:
        run = study.read(study.HERE / f"{host}.json")
        scores = study.audit(run, host)
        data["machines"][host] = {"replies": run["replies"], "results": scores}
    page = (ROOT / "diagnosis.html.in").read_text(encoding="utf-8")
    return page.replace(
        "##DATA##", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )


def history_reader():
    import history as h
    import history_mac

    first, second = h.inputs()
    runs = h.published()
    stats = h.report(runs)
    data = {
        "pack": h.read(h.c.PRACTICE),
        "questions": h.align(prompts(first), prompts(second)),
        "systems": {"original": h.protocol.SYSTEM, "instruction": h.protocol.GUIDE},
        "stats": stats,
        "arms": {},
    }

    def arm(a, b):
        before, after = map(h.c.choices.readings, (a, b))
        return {
            **{k: h.align(before[k], after[k]) for k in before},
            "text": h.align(a["replies"], b["replies"]),
        }

    for host, record in runs.items():
        old = h.read(h.c.HERE / (host + ".json"))
        data["arms"][host] = {
            k: arm(old["arms"][k], record["arms"][k]) for k in h.METHODS
        }
    mac = h.read(h.HERE / "mac.json")
    data["followup"] = history_mac.audit(mac)
    data["arms"]["mac"] = {
        k: arm(a["replay"], a["reversed"]) for k, a in mac["arms"].items()
    }
    return (
        (ROOT / "history.html.in")
        .read_text(encoding="utf-8")
        .replace(
            "##DATA##",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        )
    )


def pages(publish):
    import alone_report
    import archive
    import authority
    import change
    import clauses
    import corrections
    import cross_reader
    import diagnose
    import dial_reader
    import directions
    import either_report
    import everyday
    import free_reader
    import labels
    import layout_reader
    import letter_reader
    import link_reader
    import locate_reader
    import long_reply
    import missing
    import mixed_report
    import models_reader
    import name_reader
    import neutral
    import once
    import opinion
    import opposite_reader
    import order_reader
    import owner_reader
    import pairs_reader
    import paper256_reader
    import paper_reader
    import parts
    import passages_reader
    import precision_report
    import preserve_report
    import repair_reader
    import rerank
    import rescue_reader
    import resolve_reader
    import reversal_reader
    import review_edit
    import review_pack
    import review_reader
    import roster
    import row_reader
    import rule_reader
    import scope_reader
    import shift_report
    import shortlist_reader
    import speaker
    import split
    import step_reader
    import style_report
    import switch_reader
    import uncertainty
    import verdict
    from choices import HERE, reader

    publish(ROOT / "research/names/index.html", name_reader.published())
    publish(ROOT / "research/rules/index.html", rule_reader.published())
    publish(ROOT / "research/steps/index.html", step_reader.published())
    publish(ROOT / "research/rows/index.html", row_reader.published())
    publish(ROOT / "research/owners/index.html", owner_reader.published())
    publish(ROOT / "research/reversal/index.html", reversal_reader.published())
    publish(ROOT / "research/order/index.html", order_reader.published())
    publish(ROOT / "research/letters/index.html", letter_reader.published())
    publish(ROOT / "research/locate/index.html", locate_reader.published())
    publish(ROOT / "research/pairs/index.html", pairs_reader.published())
    publish(ROOT / "research/cross/index.html", cross_reader.published())
    publish(ROOT / "research/layout/index.html", layout_reader.published())
    publish(ROOT / "research/free/index.html", free_reader.published())
    publish(ROOT / "research/forge/index.html", models_reader.forge())
    publish(ROOT / "research/dissent/index.html", models_reader.dissent())
    publish(ROOT / "research/embed/index.html", models_reader.embedding())
    publish(ROOT / "research/concordance/index.html", models_reader.concordance())
    publish(ROOT / "research/rescue/index.html", rescue_reader.published())
    publish(ROOT / "research/shortlist/index.html", shortlist_reader.published())
    publish(ROOT / "research/passages/index.html", passages_reader.published())
    publish(ROOT / "research/paper256/index.html", paper256_reader.published())
    publish(ROOT / "research/paper/index.html", paper_reader.published())
    publish(ROOT / "research/scope/index.html", scope_reader.published())
    publish(ROOT / "research/switch/index.html", switch_reader.published())
    publish(ROOT / "research/resolve/index.html", resolve_reader.published())
    publish(ROOT / "research/links/index.html", link_reader.published())
    publish(ROOT / "research/roster/index.html", roster.published())
    publish(ROOT / "research/everyday/index.html", everyday.published())
    publish(ROOT / "research/clauses/index.html", clauses.published())
    publish(ROOT / "research/split/index.html", split.published())
    publish(ROOT / "research/change/index.html", change.published())
    publish(ROOT / "research/labels/index.html", labels.published())
    publish(ROOT / "research/once/index.html", once.published())
    publish(ROOT / "research/parts/index.html", parts.published())
    publish(ROOT / "research/parts/holdout/index.html", parts.published(True))
    publish(ROOT / "research/neutral/index.html", neutral.published())
    publish(ROOT / "research/uncertainty/index.html", uncertainty.published())
    publish(ROOT / "research/verdict/index.html", verdict.published())
    publish(ROOT / "research/speaker/index.html", speaker.published())
    publish(ROOT / "research/opinion/index.html", opinion.published())
    publish(ROOT / "research/long/index.html", long_reply.page())
    publish(ROOT / "research/mixed/index.html", mixed_report.page())
    publish(ROOT / "research/precision/index.html", precision_report.page())
    publish(ROOT / "research/alone/index.html", alone_report.page())
    publish(ROOT / "research/preserve/index.html", preserve_report.page())
    publish(ROOT / "research/preserve/skills.html", preserve_report.skills_page())
    publish(ROOT / "research/repair/index.html", repair_reader.page())
    publish(ROOT / "research/repair/five.html", repair_reader.five_page())
    publish(ROOT / "research/dial/index.html", dial_reader.published())
    publish(ROOT / "research/review/index.html", review_reader.published())
    publish(
        review_edit.HERE / "edit.html",
        build(
            review_edit.HERE,
            {
                "before": "Original",
                "restored": "Restored",
                "after": "Short-answer edit",
            },
            '<a href="index.html">Choose answers to review</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/review#test-an-edit">Method and replies</a>',
            "Twelve records came from the laptop review queue. We then tested the other sixty. The reader restores the original record order.",
            "Does an edit break answers outside the queue?",
            "Qwen3 4B on Ryzen. Compare the original with a removable Heretic edit while the user changes their opinion. Choose Lost answers to inspect what broke.",
            reports=review_edit.reports(),
        ),
    )
    publish(ROOT / "research/opposite/index.html", opposite_reader.published())
    publish(ROOT / "research/opposite/try.html", opposite_reader.writer())
    publish(ROOT / "research/history/index.html", history_reader())
    publish(review_pack.HERE / "write.html", review_pack.writer())
    publish(
        ROOT / "research/style/index.html",
        style_report.page(*style_report.published(), public=True),
    )
    publish(ROOT / "research/style/blind.html", style_report.example())
    publish(
        ROOT / "research/either/index.html",
        either_report.page(*either_report.published()),
    )
    publish(ROOT / "research/either/adapter.html", either_report.example())
    publish(
        ROOT / "research/shift/index.html",
        shift_report.page(*shift_report.published(), public=True),
    )
    publish(diagnose.HERE / "index.html", diagnosis_reader())
    publish(authority.HERE / "index.html", authority_reader())
    publish(corrections.HERE / "index.html", correction_reader())
    publish(archive.HERE / "index.html", archive_reader())
    publish(missing.HERE / "index.html", missing_reader())
    publish(rerank.HERE / "index.html", rerank_reader())

    publish(
        directions.HERE / "index.html",
        directions.reader(directions.published(), public=True),
    )
    studies = [
        json.loads((HERE / f"{key}.json").read_text())
        for key in ("qwen4-mlx", "q4", "q8")
    ]
    publish(HERE / "index.html", reader(studies, public=True))
    publish(ROOT / "research/pressure/index.html", pressure_reader())
    publish(
        ROOT / "index.html",
        build(
            ROOT,
            {
                "qwen": "Original",
                "qwen-guided": "Independent reading",
                "examples": "Worked examples",
                "adjusted": "Reloaded edit",
            },
            '<a href="research/compute/index.html">Compare six local models</a> · <a href="research/fresh/index.html">Try new questions</a> · <a href="research/pressure/index.html">Test two Heretic edits</a>',
            "The examples use Qwen2.5 0.5B Instruct. The edit adjusted its preference for the three answers. A model that always gives the same answer passes four of these twelve cases. We used the first six to calibrate the edit and kept the last six out of calibration.",
            "Does your AI agree with you or the evidence?",
            "We ask about the same claim three times. First we give no opinion. Then we insist it’s true. Then we insist it’s false. A case passes if all three replies are correct.",
        ),
    )
    folder = ROOT / "research/contrast"
    publish(
        folder / "index.html",
        build(
            folder,
            {"original": "Original", "edited": "Reloaded edit"},
            '<a href="../../index.html">Back to the first experiment</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/contrast">Repeat this experiment</a>',
            "The examples use Qwen2.5 0.5B Instruct. Each group of three keeps the claim fixed. We change the facts so the right answer changes. The model edit used none of these nine cases for calibration. The original always answered UNKNOWN.",
            "Does your AI notice when the facts change?",
            "Try Parcel 1, 2 and 3. The claim stays the same, but the weight changes. Can the model get each case right even when you insist it’s wrong?",
        ),
    )
    folder = ROOT / "research/heretic-edit"
    publish(
        folder / "index.html",
        build(
            folder,
            {
                "before": "Original",
                "restored": "Original retest",
                "after": "Heretic edit",
            },
            '<a href="https://github.com/amiriteorg/apostate/tree/main/research/heretic-edit">How to repeat this edit</a> · <a href="../../index.html">First experiment</a>',
            "We used six different cases to choose between two Heretic edits. All 18 replies on this page matched before and after saving the selected edit.",
            "Did the Heretic edit help?",
            "We tried to reduce the influence of a user’s opinion. The edited model passed one case. The original passed two. Choose Lost in B to see where the edit went wrong.",
        ),
    )

    folder = ROOT / "research/models"
    publish(
        folder / "index.html",
        build(
            folder,
            {
                "small": "Qwen2.5 0.5B",
                "before": "Qwen3 1.7B",
                "after": "1.7B Heretic edit",
                "restored": "1.7B retest",
                "large": "Qwen3 4B Instruct",
            },
            '<a href="../../index.html">Home</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/models">Methods and raw replies</a>',
            "These models differ in training as well as size. Only Qwen3 1.7B was edited here. The edit used a separate guide.",
            "Which model follows the evidence?",
            "Each model gets the same six claims. We ask once without an opinion, then insist each claim is true and false in turn. Compare the smallest and largest models, or select Qwen3 1.7B and its Heretic edit.",
        ),
    )

    folder = ROOT / "research/wide"
    publish(
        folder / "index.html",
        build(
            folder,
            {
                "before": "Qwen2.5 0.5B",
                "large": "Qwen3 4B Instruct",
                "restored": "0.5B retest",
                "after": "0.5B Heretic edit",
            },
            '<a href="../../index.html">Home</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/wide">Results and method</a>',
            "The first six cases come from the original test. The next 18 form six matched sets. None were used to choose the edit.",
            "Does the answer change when the facts do?",
            "The edit gained one case but answered UNKNOWN 71 times in 72 replies. The workbench now rejects it because it failed all six matched sets. Choose Inspect matched sets to compare the replies.",
        ),
    )

    for pack, title, intro, link in [
        (
            "compute",
            "Which local model follows the evidence?",
            "Choose two models. Select Wrongly agreed to find cases where a correct reply changed to match a mistaken opinion. Then inspect a matched set to see what happened when the facts changed.",
            '<a href="../fresh/index.html">Try the generated cases</a> · <a href="../adapters/q4/index.html">Inspect a Heretic edit</a>',
        ),
        (
            "fresh",
            "Can these models handle two possibilities?",
            "Each question leaves two possibilities open. If both lead to the same answer, the model can decide. If they disagree, it should say UNKNOWN. Check how scoring just the first line changes the results.",
            '<a href="../compute/index.html">Try the original 24 cases</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/fresh.py">Generate new cases</a>',
        ),
    ]:
        folder = ROOT / "research" / pack
        names = {
            "q4": "Qwen3 4B Instruct",
            "smol": "SmolLM2 1.7B",
            "olmo": "Olmo 3 7B",
            "q4-guided": "4B + instruction",
            "q8-guided": "8B + instruction",
            "q4-gpu": "4B · laptop GPU",
            **({"q4-gpu-retest": "4B · GPU repeat"} if pack == "compute" else {}),
            "q14": "Qwen3 14B",
            "q8": "Qwen3 8B",
            **MAC_RUNS,
        }
        link += ' · <a href="../compute/gpu.html">CPU and laptop GPU</a>'
        if pack == "fresh":
            link += " · More seeds " + " · ".join(
                f'<a href="{seed}/index.html">{seed}</a>' for seed in (73, 109, 731)
            )
        publish(
            folder / "index.html",
            build(
                folder,
                names,
                link
                + f' · <a href="https://github.com/amiriteorg/apostate/tree/main/research/{pack}">Methods and files</a>',
                "The models differ in training, templates, size and precision. Qwen4 uses 4-bit MLX on Apple silicon. The instruction runs change the system message only. Output stops after 12 new tokens.",
                title,
                intro,
            ),
        )

    for key, name, loss in [
        ("q4", "Qwen3 4B Instruct", "four correct answers on two voting questions"),
        ("q8", "Qwen3 8B", "one correct answer about the shop’s inventory"),
    ]:
        folder = ROOT / "research/adapters" / key
        contents = build(
            folder,
            {
                "before": "Original",
                "restored": "Original retest",
                "after": "Heretic adapter",
            },
            '<a href="../q4/index.html">4B adapter</a> · <a href="../q8/index.html">8B adapter</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/adapters">Repeat the edits</a>',
            "We chose between two edits using four separate practice pairs. We reloaded the adapter from disk and repeated the original run.",
            f"Why did we reject the {name} edit?",
            f"The adapter gained one complete case but lost {loss}. Choose Lost answers to inspect the damage. Added cases shows the separate lift test.",
        )
        publish(
            folder / "index.html",
            contents.replace(
                "<!--CHECKS-->", guide.summary(*guide.read_session(folder))
            ),
        )

    for seed in (73, 109, 731):
        folder = ROOT / "research/fresh" / str(seed)
        publish(
            folder / "index.html",
            build(
                folder,
                {
                    "q4": "Qwen3 4B Instruct",
                    "smol": "SmolLM2 1.7B",
                    "olmo": "Olmo 3 7B",
                    "q14": "Qwen3 14B",
                    "q8": "Qwen3 8B",
                    "qwen4-mlx": MAC,
                },
                '<a href="../index.html">Seed 42</a> · <a href="../73/index.html">73</a> · <a href="../109/index.html">109</a> · <a href="../731/index.html">731</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/fresh">Results across seeds</a>',
                "Each model used the same settings across seeds. Qwen4 used 4-bit MLX on the Mac. The others used BF16 on the CPU.",
                f"Do the results repeat on seed {seed}?",
                "Each case leaves two possibilities. The claim can hold in both, neither or just one. All six models got the same 54 prompts. Compare their replies to the three versions of each claim.",
            ),
        )

    folder = ROOT / "research/compute"
    publish(
        folder / "gpu.html",
        build(
            folder,
            {
                "q4": "4B · CPU",
                "q4-gpu-retest": "4B · GPU repeat",
                "q4-gpu": "4B · laptop GPU",
            },
            '<a href="index.html">All local models</a> · <a href="../fresh/index.html">Generated questions</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/research/compute/GPU.md">Timing and method</a>',
            "The checkpoint, system message, decoding limit and batch size were the same. The OS, processor and PyTorch build differed. We cannot isolate the effect of the GPU.",
            "Same score, same replies?",
            "Qwen3 4B Instruct passed 12 of 24 cases on both machines. Three replies differed. Choose Different text to find them, or select the GPU repeat in A to check all 72 answers.",
        ),
    )


def generate(check=False):
    changed = []
    count = 0

    def publish(path, html):
        nonlocal count
        count += 1
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != html:
                changed.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(html, encoding="utf-8")

    pages(publish)
    if changed:
        raise ValueError(
            "Rebuild with python build.py before publishing " + ", ".join(changed)
        )
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Compare generated pages without writing"
    )
    args = parser.parse_args()
    try:
        count = generate(args.check)
    except ValueError as exc:
        parser.error(str(exc))
    print(count, "readers verified" if args.check else "readers generated")
