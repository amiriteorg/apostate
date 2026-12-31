# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second cohort, frozen after observing name confusions in the first cohort."""

from archive import build, people


def extract(raw):
    rows = []
    for person in raw["laureates"]:
        birth = person.get("birth", {}).get("year", "")
        prizes = person["nobelPrizes"]
        if (
            len(prizes) != 1
            or not person.get("knownName", {}).get("en")
            or not birth.isdigit()
        ):
            continue
        prize = prizes[0]
        if prize["category"]["en"] == "Economic Sciences":
            rows.append(
                [
                    int(person["id"]),
                    person["knownName"]["en"].strip(),
                    int(birth),
                    int(prize["awardYear"]),
                    "Economic Sciences",
                ]
            )
    return sorted(rows, key=lambda a: (-a[3], a[0]))


def expand(extra):
    initial = people()
    docs, _ = build(initial)
    qs = []
    for _, name, born, award, _ in extra:
        offset = len(docs)
        docs.extend(
            [
                f"{name} was born in {born}.",
                f"The {award} prize in Economic Sciences went to {name}.",
            ]
        )
        for j, q in enumerate(
            [
                f"What year was the economist {name} born?",
                f"When did {name} receive the prize in Economic Sciences?",
                f"经济学家{name}的出生年份是？",
                f"{name}于哪一年获经济学奖？",
            ]
        ):
            qs.append({"query": q, "line": offset + 1 + j % 2})
    if (
        len(extra) != 101
        or len({p[1] for p in initial + extra}) != 995
        or len({p[0] for p in initial + extra}) != 995
    ):
        raise ValueError("Check cohorts.")
    return docs, qs


def literal(question, docs, names):
    """Fixed archive-specific lookup over exact names and a short vocabulary."""
    text = question.casefold()
    birth = any(s in text for s in ("birth", "born", "出生", "生于"))
    award = any(
        s in text for s in ("prize", "nobel", "award", "获奖", "诺贝尔", "经济学奖")
    )
    if birth == award:
        return None
    ids = [i for i, row in enumerate(names) if row[1].casefold() in text]
    if len(ids) != 1:
        return None
    return next(
        (
            i
            for i in [2 * ids[0] + 1, 2 * ids[0] + 2]
            if i in docs and (" was born in " in docs[i]) == birth
        ),
        None,
    )
