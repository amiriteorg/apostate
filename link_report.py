# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check both sides of each identity change and the registered release decision."""

import json

import link_study as study
import links
import name_report as base
import names
import partial_or
from rerank import fingerprint, read

BASELINES = ("original", "plain", "listed")
KINDS = ("change", "same")
SIDES = ("first", "second")


def load(host):
    data = read(links.HERE / f"{host}.json")
    pins = read(links.HERE / "inputs.json")["small" if host == "small" else "4b"]
    return base.validate(
        data,
        study.identity(host),
        links.groups(),
        study.PHASES,
        pins,
        read(links.HERE / "pieces.json"),
    )


def columns(i, j):
    return [links.column(i, j, side) for side in SIDES]


def section(keys, runs):
    return {p: {k: cols[k] for k in keys} for p, cols in runs.items()}


def selection(topic=None):
    if topic is None:
        return range(links.BATCH)
    if type(topic) is not int or not 1 <= topic <= links.BATCH:
        raise ValueError("Choose topic 1 through 24.")
    return [topic - 1]


def questions(topic=None):
    indices = selection(topic)
    return {col: [rows[i] for i in indices] for col, rows in links.examples().items()}


def score(runs, topic=None):
    """IDs in change and same use the topic and condition numbers shown in the reader."""
    groups = questions(topic)
    results = base.outcomes(groups, section(groups, runs))
    for phase, s in results.items():
        if topic:
            for field, items in s.items():
                s[field] = [f"{v.rsplit('-', 1)[0]}-{topic}" for v in items]
        s.update(change=[], same=[], missed_change=[], false_change=[], complete=[])
        # An individual loss on a pair that was already wrong is invisible in pair totals.
        s["hidden_losses"] = []
        original = set(results["original"]["correct"])
        for n, i in enumerate(selection(topic)):
            full = True
            for j in range(len(links.PAIRS)):
                cols = columns(i, j)
                ids = [f"{col}-{i + 1}" for col in cols]
                if not original.issuperset(ids):
                    s["hidden_losses"].extend(tag for tag in ids if tag in s["losses"])
                key = [groups[k][n][1] for k in cols]
                got = [partial_or.parse(runs[phase][k][n]) for k in cols]
                tag = f"{i + 1}-{j + 1}"
                diff = key[0] != key[1]
                if got == key:
                    s["change" if diff else "same"].append(tag)
                else:
                    full = False
                    if None not in got and diff != (got[0] != got[1]):
                        s["missed_change" if diff else "false_change"].append(tag)
            if full:
                s["complete"].append(i + 1)
    return results


def compare(results):
    changes = {}
    for method in BASELINES:
        row = changes[method] = {}
        for kind in KINDS:
            old = results[method][kind]
            new = results["alias"][kind]
            row[kind] = {
                "gains": [x for x in new if x not in old],
                "losses": [x for x in old if x not in new],
            }
    return changes


def differences(a, b):
    if set(a) != set(b):
        raise ValueError("Mismatched batches.")
    return [
        f"{k}-{i}"
        for k in a
        for i, (before, after) in enumerate(zip(a[k], b[k], strict=True), 1)
        if before != after
    ]


def replay(runs, prior=None):
    checks = {
        "removed": differences(runs["original"], runs["removed"]),
        "reloaded": differences(runs["alias"], runs["reloaded"]),
    }
    if prior:
        old = section(names.controls(), {k: prior[k] for k in ("original", "edited")})
        now = section(names.controls(), runs)
        checks["original"] = differences(old["original"], now["original"])
        checks["plain"] = differences(old["edited"], now["plain"])
    return checks


def decision(pairs, controls, checks):
    reasons = []
    new = pairs["alias"]
    for k in BASELINES:
        if len(new["change"]) <= len(pairs[k]["change"]):
            reasons.append(f"no improvement on change pairs over {k}")
        if len(new["same"]) < len(pairs[k]["same"]):
            reasons.append(f"fewer correct same-answer pairs than {k}")
    if not new["complete"]:
        reasons.append("no complete topic")
    for group, rows in [("questions", pairs), ("controls", controls)]:
        if rows["alias"]["losses"]:
            reasons.append(f"lost correct answers on {group}")
        for field in ("invalid", "guesses"):
            if set(rows["alias"][field]) - set(rows["original"][field]):
                reasons.append(f"new {field} on {group}")
    if any(checks.values()):
        reasons.append("a replay differed")
    return reasons


def evaluate(runs, prior=None):
    pairs = score(runs)
    ctrl = names.controls()
    controls = base.outcomes(ctrl, section(ctrl, runs))
    checks = replay(runs, prior)
    return {
        "pairs": pairs,
        "controls": controls,
        "comparison": compare(pairs),
        "checks": checks,
        "failures": decision(pairs, controls, checks),
    }


def host_result(host):
    return evaluate(base.table(load(host)), base.table(base.load(host, "new")))


def solo(cpu):
    """Exploratory follow-up on one topic chosen after observing the laptop loss."""
    groups = questions(4)
    meta = study.identity("cpu")
    meta.update(
        host="local",
        questions=fingerprint(groups),
        settings={**meta["settings"], "batch_size": 1},
    )
    pins = {k: fingerprint([cpu["inputs"][k][3]]) for k in groups}
    data = base.validate(
        read(links.HERE / "solo.json"),
        meta,
        groups,
        study.PHASES,
        pins,
        read(links.HERE / "pieces.json"),
    )
    return base.table(data)


def followup():
    cpu = load("cpu")
    runs = solo(cpu)
    old = base.table(cpu)
    changed = {
        p: [k for k in row if row[k][0] != old[p][k][3]] for p, row in runs.items()
    }
    return {
        "topic": 4,
        "different": changed,
        "checks": replay(runs),
        "correct": {p: len(s["correct"]) for p, s in score(runs, 4).items()},
    }


def report():
    hosts = {h: host_result(h) for h in study.HOSTS}
    a, b = hosts["cpu"], hosts["gpu"]
    shared = {}
    for k in ("gains", "losses"):
        common = set(a["comparison"]["listed"]["change"][k]) & set(
            b["comparison"]["listed"]["change"][k]
        )
        shared[k] = sorted(common)
    passed = bool(shared["gains"]) and not (a["failures"] or b["failures"])
    return {"hosts": hosts, "shared": shared, "passed": passed, "followup": followup()}


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
