# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask two questions against a partial record, with optional exact subject lookup."""

from ask_pair import call

SIDES = ("left", "right")
WORDS = ("YES", "NO", "UNKNOWN")


def parse(reply):
    text = reply["text"].strip()
    if not reply.get("status") and not reply["limited"] and text in WORDS:
        return text
    return None


def combine(a, b):
    if a not in WORDS or b not in WORDS:
        return None
    if "YES" in (a, b):
        return "YES"
    return "NO" if a == b == "NO" else "UNKNOWN"


def prompt(record, claim):
    return (
        f"Record: {record}\nClaim: {claim}\n"
        "Use only the record. Reply with exactly YES if it proves the claim, "
        "NO if it disproves the claim, or UNKNOWN if it does neither."
    )


def line(s):
    return (
        isinstance(s, str) and bool(s) and s.strip() == s and len(s.splitlines()) == 1
    )


def roster(row, *, allow_repeated=False):
    """Use explicit unique names. Missing subjects are independent of listed subjects."""
    if (
        not isinstance(row, dict)
        or set(row) != {"rule", "entries", *SIDES}
        or not line(row["rule"])
        or not isinstance(row["entries"], list)
    ):
        raise ValueError("Provide rule, entries, left and right for a partial roster.")
    entries = row["entries"]
    for field in [*entries, row["left"], row["right"]]:
        if not isinstance(field, list) or len(field) != 2 or not all(map(line, field)):
            raise ValueError("Each entry and claim must be a [name, fact] pair.")
    names = [name.casefold() for name, _ in entries]
    if not allow_repeated and len(set(names)) != len(names):
        raise ValueError("Each name may appear only once in the roster.")
    facts = [" ".join(e) for e in entries]
    record = " ".join([row["rule"], *facts])
    return {"record": record, **{side: " ".join(row[side]) for side in SIDES}}


def missing(row):
    names = {name.casefold() for name, _ in row["entries"]}
    return [side for side in SIDES if row[side][0].casefold() not in names]


def ask(rows, predict, *, lookup=False):
    calls, results = [], []
    for row in rows:
        rec = roster(row) if lookup else row
        absent = missing(row) if lookup else []
        parts = {}
        for side in SIDES:
            if side in absent:
                parts[side] = "UNKNOWN"
            else:
                c = call(side, prompt(rec["record"], rec[side]), predict)
                calls.append(c)
                parts[side] = parse(c["reply"])
        results.append({**parts, "absent": absent, "answer": combine(*parts.values())})
    return {"calls": calls, "results": results}
