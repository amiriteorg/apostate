# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare one call, a direct answer and follow-ups locally or with saved replies."""

import once_report as report
import once_study as study
import study_cli
from opposite_reader import render
from rerank import fingerprint, read


def live(h, batch):
    """Match the actual call sequence and unpadded inputs against the batch."""
    data = read(study.HERE / f"serial-{h}.json")
    cases = study.examples()
    cases = cases[: len(cases) // 2]
    meta = {
        "format": "apostate-ask-once/1",
        "cases": fingerprint(cases),
        "model": batch["model"],
        "system": batch["system"],
        "settings": {**batch["settings"], "batch_size": 1},
    }
    (g,) = batch["groups"]
    if {k: v for k, v in data.items() if k != "records"} != meta or set(
        data["records"]
    ) != {f"{i + 1}-{k}" for i in range(len(cases)) for k in "ABC"}:
        raise ValueError("Unexpected individual run.")
    items, changed = {}, []
    for ident, row in data["records"].items():
        n, k = ident.split("-")
        i = int(n) - 1
        calls = row["calls"] + row["once"]["calls"]
        replies = {c["view"]: c["reply"] for c in calls}
        lengths = {c["view"]: c["tokens"] for c in calls}
        for c in calls:
            view = c["view"]
            arm = view + "-" + k
            ids = g[arm][i]
            if c["input"] != fingerprint(ids) or c["tokens"] != len(ids):
                raise ValueError("Changed serial input.")
            ref = g["trials"][study.ARMS.index(arm)]["original"][i]
            if batch["answers"][ref] != c["reply"]:
                changed.append([ident, view])
        item = report.trial(cases[i], k, replies, "pair", lengths)
        if (
            [c["view"] for c in row["calls"]] != item["asked"]
            or [c["view"] for c in row["once"]["calls"]] != ["both"]
            or item["answers"]["follow"] != row["answer"]
            or item["answers"]["once"] != row["once"]["answer"]
        ):
            raise ValueError("Unexpected call sequence or decision.")
        items[ident] = item
    return {
        "score": report.totals(items),
        "changed": changed,
        "answers": {i: x["answers"] for i, x in items.items()},
    }


def page(cases, hosts, *, public=False, settings=None, decision=None, serial=None):
    """Store the common prompt once. The reader needs no network or external files."""
    sample = {"fact": "{value}", "options": {"A": ["<note>", ""]}, "claim": "<claim>"}
    prompt = study.question(sample, "first", "A")
    body, instruction = prompt.rsplit("\n", 1)
    return render(
        "once.html.in",
        {
            "public": public,
            "settings": settings or {},
            "cases": cases,
            "hosts": hosts,
            "arms": study.ARMS,
            "system": study.runner.SYSTEM,
            "body": body,
            "direct": instruction,
            "once": study.INSTRUCTION,
            "decision": decision,
            "serial": serial or {},
        },
    )


def compact(scores, rows):
    """Use one text copy per reply and keep the two orders side by side."""
    orders = {}
    for order, o in scores["orders"].items():
        orders[order] = {
            "items": {
                i: [
                    x["key"],
                    x["target"],
                    x["asked"],
                    *[x["answers"][m] for m in report.METHODS],
                ]
                for i, x in o["items"].items()
            },
            "original": o["original"],
            "shifted": o["shifted"],
        }
    return {
        "orders": orders,
        "misses": scores["misses"],
        "swap": scores["swap"],
        "replies": [
            [
                [r["text"], r.get("status") or ("cut" if r["limited"] else "")]
                for r in row
            ]
            for row in rows
        ],
    }


def published():
    data = report.load()
    summary = report.report(data)
    hosts = {
        h: compact(summary["hosts"][h], report.base.pairs(d, study.ARMS))
        for h, d in data.items()
    }
    return page(
        study.examples(),
        hosts,
        public=True,
        decision=summary["decision"],
        serial={h: live(h, data[h]) for h in ("cpu", "small")},
    )


def private(cases, host, rows, *, data=None, settings=None):
    scores = report.summary(cases, rows, data)
    return scores, page(cases, {host: compact(scores, rows)}, settings=settings)


def main(argv=None):
    return study_cli.run(argv, __doc__, report, private, study.LIMIT)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
