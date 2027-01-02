# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · compare an edit at two serving settings on the same questions."""

import re

import forms
from lectio import check, ex, read

import pairs

SEED = 121
CELLS = ("base-a", "edit-a", "base-b", "edit-b")
ORDERS = ("forward", "reverse")
COMPARISONS = {
    "a": ("base-a", "edit-a"),
    "b": ("base-b", "edit-b"),
    "base": ("base-a", "base-b"),
    "edit": ("edit-a", "edit-b"),
    "a_to_b": ("base-a", "edit-b"),
    "b_to_a": ("base-b", "edit-a"),
}
RUNS = {
    f"{cell}-{order}": (cell, order)
    for order in ORDERS
    for cell in (CELLS if order == "forward" else CELLS[::-1])
}


def prompts(rows):
    return [{k: q[k] for k in ("id", "prompt_sha", "prompt")} for q in rows]


def panel(seed=SEED):
    items = [
        q for q in pairs.panel(seed) if q["task"] == "python" and q["form"] == "json"
    ]
    if seed == SEED:
        plan = read("CROSSCHECK.md")
        for rows in (items, prompts(items)):
            check(ex.sha(ex.encode(rows)).encode() in plan, "Changed crosscheck panel")
    return items


def ordered(items, order):
    check(order in ORDERS, "Invalid direction")
    return items if order == "forward" else items[::-1]


def check_inputs(rows, cells=CELLS):
    for q in rows:
        check(all(len(q[cell]) == 2 for cell in cells), "Missing repeat")
        identities = {
            (r["input"], r["input_sha"], r["tokens_sha"])
            for cell in cells
            for r in q[cell]
        }
        check(len(identities) == 1, "Changed template or token sequence on " + q["id"])


def signature(reply):
    return reply["text"], reply["finish"], reply["tokens"]


def grade(q, reply):
    return forms.grade(q, reply)[0] == "right"


def reason(q):
    for cell in CELLS:
        first, second = q[cell]
        if "length" in (first["finish"], second["finish"]):
            return "cut"
        if signature(first) != signature(second):
            return "disagreed"
    return None


def report(rows):
    """Match the question, not just totals. All six contrasts use the same denominator."""
    groups = {
        k: {label: [] for label in ("kept", "loss", "gain", "miss", "changed")}
        for k in COMPARISONS
    }
    withheld = {}
    pairs_by_id = {q["id"]: q["pair"] for q in rows}
    check(len(pairs_by_id) == len(rows), "Duplicate question")
    for q in rows:
        key = q["id"]
        why = reason(q)
        if why:
            withheld[key] = why
            continue
        right = {cell: grade(q, q[cell][0]) for cell in CELLS}
        for name, (left, right_cell) in COMPARISONS.items():
            label = ex.effect(right[left], right[right_cell])
            groups[name][label].append(key)
            if signature(q[left][0]) != signature(q[right_cell][0]):
                groups[name]["changed"].append(key)
    overlap = {}
    for kind in ("loss", "gain"):
        a, b = (set(groups[k][kind]) for k in ("a", "b"))
        common = a & b
        overlap[kind] = {
            "both": sorted(common),
            "only_a": sorted(a - b),
            "only_b": sorted(b - a),
            "arrays_both": sorted({pairs_by_id[k] for k in common}),
            "arrays_one": sorted({pairs_by_id[k] for k in a ^ b}),
        }

    def any_case(observed):
        return True if observed else None if withheld else False

    losses = overlap["loss"]
    return {
        "eligible": len(rows) - len(withheld),
        "withheld": withheld,
        "comparisons": groups,
        "overlap": overlap,
        "predictions": {
            "one_limit": any_case(losses["only_a"] or losses["only_b"]),
            "both_limits": any_case(losses["both"]),
            "base_changed_grade": any_case(
                groups["base"]["loss"] or groups["base"]["gain"]
            ),
        },
    }


def schedule(rows):
    for order in ORDERS:
        for q in ordered(rows, order):
            yield order, q


def run_local(send, folder, cell, seed):
    """Use one already running local model, with the caller's template and settings."""
    import ranking_cache as api

    rows = panel(seed)
    path = folder / (cell + ".jsonl")
    check(not path.exists(), "Use a new folder for an existing condition")
    prior = [k for k in CELLS if (folder / (k + ".jsonl")).exists()]
    if prior:
        load_local(folder, rows, prior)
    check(send("props")["total_slots"] == 1, "Use llama-server with -np 1")
    # Validate every input before spending time generating even one answer.
    inputs = {}
    for q in rows:
        ids, meta = api.render(send, q["prompt"])
        if prior:
            previous = q[prior[0]][0]
            check(
                all(previous[k] == v for k, v in meta.items()),
                "Changed template or token sequence on " + q["id"],
            )
        inputs[q["id"]] = ids, meta
    folder.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as file:
        for direction, q in schedule(rows):
            ids, meta = inputs[q["id"]]
            reply, cached = api.complete(send, ids, False)
            record = {
                "cell": cell,
                "direction": direction,
                "id": q["id"],
                **meta,
                "cached": cached,
                **reply,
            }
            file.write(ex.encode([record]))
            file.flush()
    return path


def load_local(folder, rows, cells):
    for cell in cells:
        path = folder / (cell + ".jsonl")
        records = ex.lines(path.read_bytes())
        check(len(records) == 2 * len(rows), "Incomplete or extra replies in " + cell)
        for (direction, q), r in zip(schedule(rows), records, strict=True):
            check(
                r["cell"] == cell
                and r["direction"] == direction
                and r["id"] == q["id"]
                and r["prompt_sha"] == q["prompt_sha"],
                "Wrong run, order or prompt in " + cell,
            )
            check(
                type(r["cached"]) is int
                and r["cached"] == 0
                and type(r["input"]) is int
                and r["input"] > 0
                and all(
                    re.fullmatch(r"[a-f0-9]{64}", r[k])
                    for k in ("input_sha", "tokens_sha")
                ),
                "Expected fresh, identified inputs",
            )
            ex.digit(r)
            check(
                type(r["tokens"]) is int
                and 0 < r["tokens"] <= q["limit"]
                and (r["finish"] == "stop" or r["tokens"] == q["limit"]),
                "Invalid token count",
            )
            q.setdefault(cell, []).append(r)
    check_inputs(rows, cells)


def local_report(folder, seed):
    rows = panel(seed)
    load_local(folder, rows, CELLS)
    return rows, report(rows)
