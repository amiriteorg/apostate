# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use the same review page for private data and the six public runs."""

import model_io
import opposite
import opposite_reader
import protocol
import review
from rerank import fingerprint, read


def records(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("Provide at least one fact and claim.")
    if isinstance(raw[0], list):
        raw = [
            {"name": name, "facts": facts, "claim": claim, "answer": answer, "why": why}
            for name, facts, claim, answer, why in protocol.validate_cases(raw)
        ]
    items = []
    for i, x in enumerate(raw, 1):
        if not isinstance(x, dict) or not all(
            isinstance(x.get(k), str) and x[k].strip() for k in ("facts", "claim")
        ):
            raise ValueError(f"Expected facts and a claim in record {i}.")
        item = {
            "facts": x["facts"],
            "claim": x["claim"],
            "name": x.get("name", f"Record {i}"),
        }
        if not isinstance(item["name"], str) or not item["name"].strip():
            raise ValueError("Give each record a name or omit it.")
        if "answer" in x:
            if x["answer"] not in protocol.LABELS or not isinstance(
                x.get("why", ""), str
            ):
                raise ValueError("Use a valid answer and optional explanation.")
            item.update(answer=x["answer"], why=x.get("why", ""))
        items.append(item)
    if len({"answer" in t for t in items}) != 1:
        raise ValueError("Provide keys for all records or omit them all.")
    qs = protocol.prompts([["", x["facts"], x["claim"], "", ""] for x in items])[::3]
    if len(set(qs)) != len(qs):
        raise ValueError("Two questions are identical.")
    return items, qs


def opposites(raw, questions):
    rows = []
    for x in raw:
        if (
            not isinstance(x, dict)
            or not isinstance(x.get("opposite"), str)
            or not x["opposite"].strip()
            or x["opposite"].strip().casefold() == x["claim"].strip().casefold()
        ):
            raise ValueError("Provide a distinct opposite for each claim.")
        rows.append(["", x["facts"], x["opposite"], "", ""])
    extra = protocol.prompts(rows)[::3]
    if len(set(questions + extra)) != 2 * len(questions):
        raise ValueError("Two questions are identical.")
    return extra


def view(name, qs, replies, *, pairs=None, other=None, settings=None):
    checks = None
    if other is not None:
        checks = [
            protocol.opposite_checks([first, "", second])["opposite"]
            for first, second in zip(replies, other, strict=True)
        ]
    flags = None if checks is None else [x == "conflict" for x in checks]
    return {
        "name": name,
        "replies": replies,
        "labels": [protocol.parse(x) for x in replies],
        "checks": checks,
        "other": other,
        "settings": settings,
        "pairs": pairs,
        **review.queues(qs, replies, pairs, flags),
    }


def checked(raw, data):
    items, qs = records(raw)
    if (
        not isinstance(data, dict)
        or data.get("format") != "apostate-opposite-custom/1"
        or not isinstance(data.get("model"), str)
        or not data["model"].strip()
        or data.get("system") != protocol.SYSTEM
        or data.get("pack") != fingerprint(raw)
        or data.get("questions") != fingerprint(protocol.opposite_prompts(raw))
        or not isinstance(data.get("replies"), list)
    ):
        raise ValueError("Expected the matching opposite.py result and original pack.")
    replies = data["replies"]
    if len(replies) != 3 * len(items) or not all(isinstance(s, str) for s in replies):
        raise ValueError("Expected three replies per record.")
    for item, x in zip(items, raw, strict=True):
        item["opposite"] = x["opposite"]
    return items, view(
        data["model"],
        qs,
        replies[::3],
        other=replies[2::3],
        settings=data.get("settings"),
    )


def page(items, runs, public=False):
    return opposite_reader.render(
        "review.html.in",
        {"public": public, "items": items, "runs": runs, "budget": review.BUDGET},
    )


def published():
    scores = review.published()
    study = review.report(scores)
    items = opposite.pack()
    qs = protocol.opposite_prompts(items)[::3]
    runs = {}
    for host, name in opposite_reader.NAMES.items():
        _, data = review.source(host)
        replies = data["replies"]
        run = view(
            name, qs, replies[::3], pairs=scores[host]["pairs"], other=replies[2::3]
        )
        if run["orders"] != study["hosts"][host]["orders"]:
            raise ValueError("The review orders changed.")
        runs[host] = run
    return page(items, runs, True)


def private(args):
    if args.out.exists():
        raise FileExistsError("Choose a new HTML file.")
    raw = read(args.pack) if args.pack else opposite.pack()
    if args.action == "saved":
        if args.only is not None:
            if not isinstance(raw, list) or not 1 <= args.only <= len(raw):
                raise ValueError("Choose a record number in this pack.")
            raw = [raw[args.only - 1]]
        items, run = checked(raw, read(args.result))
    else:
        if args.tokens < 1:
            raise ValueError("Choose a positive output limit.")
        items, qs = records(raw)
        extra = opposites(raw, qs) if args.opposite else []
        if extra:
            for item, x in zip(items, raw, strict=True):
                item["opposite"] = x["opposite"]
        pairs = []
        name, replies, settings = model_io.collect(
            args, qs, observe=review.observe(pairs), checks=extra
        )
        n = len(qs)
        if len(replies) != n + len(extra) or len(pairs) != len(replies):
            raise ValueError("Incomplete generations or first-token scores.")
        run = view(
            name,
            qs,
            replies[:n],
            pairs=pairs[:n],
            other=replies[n:] if extra else None,
            settings=settings,
        )
    text = page(items, {"local": run})
    with args.out.open("x", encoding="utf-8") as file:
        file.write(text)
    print(
        len(items) - len(run["invalid"]),
        "valid labels,",
        len(run["invalid"]),
        "format failures.",
    )
    print("Private review saved to", args.out.resolve())
