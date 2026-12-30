# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare separate row checks with a single choice and two direct answers."""

import argparse
import json
from pathlib import Path

import name_report
import owners
import partial_or
import resolve_report as base
import resolve_study as runner
import rows
import visible
from rerank import read

METHODS = ("direct", "index", "separate")
SOURCES = ("index", "separate")


def load(host):
    return base.load(host, owners)


def word(reply, allowed):
    text = name_report.reply(reply)
    return text if text in allowed else None


def predict(replies, labels, claims):
    """No alias map, owners or key reaches this decision."""
    checks = [word(replies[p], ("YES", "NO")) for p in ("check1", "check2")]
    picks = {
        "index": word(replies["index"], ("1", "2", "NONE")),
        "separate": owners.select(*checks),
    }
    verdicts = {
        "direct": [partial_or.parse(replies[p]) for p in ("direct1", "direct2")]
    }
    for method, pick in picks.items():
        verdicts[method] = [rows.verdict(pick, labels, c) for c in claims]
    return checks, picks, verdicts


def category(pick, expected):
    if pick is None:
        return "invalid"
    if pick == "CONFLICT":
        return "conflict"
    if expected == "NONE":
        return "missing" if pick == "NONE" else "invented"
    if pick == "NONE":
        return "missed"
    return "present" if pick == expected else "wrong"


def difference(new, old):
    skip = set(old)
    return [t for t in new if t not in skip]


def score(run, topic=None, custom=None):
    if custom and topic is not None:
        raise ValueError("Choose a topic or a custom case.")
    cases = [custom] if custom else read(owners.HERE / "cases.json")
    indices = base.indices(1 if custom else topic)
    if set(run) != set(owners.groups()) or any(
        len(col) != len(indices) for col in run.values()
    ):
        raise ValueError("Provide five replies for every record and name.")
    stats = {}
    checks = stats["checks"] = {
        k: []
        for k in (
            "hits",
            "rejections",
            "false",
            "missed",
            "invalid",
            "untouched",
            "validity_changed",
            "target_changed",
        )
    }
    for method in SOURCES:
        stats[method + "_row"] = {
            k: []
            for k in (
                "present",
                "missing",
                "invented",
                "missed",
                "wrong",
                "invalid",
                "conflict",
                "listed",
                "alias",
            )
        }
    for method in METHODS:
        stats[method] = {
            k: [] for k in ("correct", "invalid", "conflict", "guesses", "complete")
        }
    for pos, i in enumerate(indices):
        for side in owners.SIDES:
            pair = f"{i + 1}-{side}"
            decisions = {}
            for state in owners.STATES:
                tag = pair + "-" + state
                row = owners.record(i, cases[i], state)
                replies = {
                    p: run[owners.column(i, state, side, p)][pos] for p in owners.PROBES
                }
                votes, picks, answers = predict(replies, row["labels"], row["claims"])
                decisions[state] = votes
                keys = owners.answers(row)
                if state == "present":
                    target = int(keys["index"]) - 1
                for j, vote in enumerate(votes, 1):
                    expected = keys["check" + str(j)]
                    if vote is None:
                        kind = "invalid"
                    elif expected == "YES":
                        kind = "hits" if vote == "YES" else "missed"
                    else:
                        kind = "false" if vote == "YES" else "rejections"
                    checks[kind].append(f"{tag}-{j}")
                for method, pick in picks.items():
                    stats[method + "_row"][category(pick, keys["index"])].append(tag)
                for method, words in answers.items():
                    for j, answer in enumerate(words, 1):
                        cid = f"{tag}-{j}"
                        key = keys["direct" + str(j)]
                        counts = stats[method]
                        if answer == key:
                            counts["correct"].append(cid)
                        elif answer is None:
                            failure = (
                                "conflict"
                                if picks.get(method) == "CONFLICT"
                                else "invalid"
                            )
                            counts[failure].append(cid)
                        elif key == "UNKNOWN":
                            counts["guesses"].append(cid)
            for method in SOURCES:
                lookup = stats[method + "_row"]
                if all(pair + "-" + state in lookup[state] for state in owners.STATES):
                    lookup[side].append(pair)
            before, after = decisions["present"], decisions["missing"]
            if before[target] == "YES" and after[target] == "NO":
                checks["target_changed"].append(pair)
            a, b = before[1 - target], after[1 - target]
            if a != b:
                checks["validity_changed" if None in (a, b) else "untouched"].append(
                    pair
                )
        for method in METHODS:
            c = stats[method]
            if sum(t.startswith(f"{i + 1}-") for t in c["correct"]) == 8:
                c["complete"].append(i + 1)
    for method in ("direct", "index"):
        old, new = stats[method], stats["separate"]
        stats["vs_" + method] = {
            "gains": difference(new["correct"], old["correct"]),
            "losses": difference(old["correct"], new["correct"]),
            "new_guesses": difference(new["guesses"], old["guesses"]),
            "new_failed": difference(
                new["invalid"] + new["conflict"], old["invalid"] + old["conflict"]
            ),
        }
    first, both = stats["index_row"], stats["separate_row"]
    stats["lost_real"] = difference(first["present"], both["present"])
    stats["new_failures"] = difference(
        both["invalid"] + both["conflict"], first["invalid"] + first["conflict"]
    )
    return stats


def metrics(runs):
    result = {mode: score(runs[mode]) for mode in runner.MODES}
    result["differences"] = differences(runs)
    return result


def differences(runs):
    return [
        f"owners-{i:02d}-{col}"
        for col in runs["batch"]
        for i, (a, b) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if a["ids"] != b["ids"]
    ]


def decision(hosts):
    common = set(range(1, owners.SIZE + 1))
    lookup, answer = [], []
    for host in ("cpu", "gpu"):
        for layout in runner.MODES:
            s = hosts[host][layout]
            run = f"{host} {layout}"
            for side in owners.SIDES:
                if len(s["separate_row"][side]) <= len(s["index_row"][side]):
                    lookup.append(f"{run} no gain for {side}")
            for k in ("lost_real", "new_failures"):
                if s[k]:
                    lookup.append(f"{run} {k}")
            direct, both = s["direct"], s["separate"]
            common.intersection_update(set(both["complete"]) - set(direct["complete"]))
            if len(both["correct"]) <= len(direct["correct"]):
                answer.append(f"{run} no gain over direct")
            for k in ("losses", "new_guesses", "new_failed"):
                if s["vs_direct"][k]:
                    answer.append(f"{run} {k}")
    if not common:
        answer.append("no shared complete repair")
    return {
        "better_source": not lookup,
        "recommend": not (lookup or answer),
        "common": sorted(common),
        "source_failures": lookup,
        "verdict_failures": answer,
    }


def visible_load():
    return base.load("gpu", visible, cases=owners.HERE / "cases.json")


def followup(original, extra):
    """Reuse the direct and choice replies. Replace only the original row checks."""
    result = {}
    repeat = {}
    for col, group in visible.groups().items():
        for i, (prompt, _) in enumerate(group):
            repeat.setdefault(prompt, []).append((col, i))
    pairs = [p for p in repeat.values() if len(p) == 2]
    useful = True
    for m in runner.MODES:
        control = score(original[m])
        current = score({**original[m], **extra[m]})
        old, new = control["checks"], current["checks"]
        lost = difference(old["hits"], new["hits"])
        invalid = difference(new["invalid"], old["invalid"])
        useful &= len(new["false"]) < len(old["false"]) and not (invalid or lost)
        result[m] = {
            "checks": new,
            "separate": current["separate"],
            "separate_row": current["separate_row"],
            "lost_hits": lost,
            "new_invalid": invalid,
            "gains": difference(
                current["separate"]["correct"], control["separate"]["correct"]
            ),
            "losses": difference(
                control["separate"]["correct"], current["separate"]["correct"]
            ),
            "changed_repeats": [
                f"owners-{i + 1:02d}-{k}"
                for (k, i), (other, j) in pairs
                if extra[m][k][i]["ids"] != extra[m][other][j]["ids"]
            ],
        }
    result["improved"] = useful
    result["differences"] = differences(extra)
    return result


def report():
    runs = {h: name_report.table(load(h)) for h in runner.HOSTS}
    results = {h: metrics(r) for h, r in runs.items()}
    return {
        **results,
        "decision": decision(results),
        "visible": followup(runs["gpu"], name_report.table(visible_load())),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        nargs="+",
        help="Compare a full run.json or the listed and alias files with the archive.",
    )
    a = p.parse_args()
    try:
        print(
            json.dumps(
                base.compare(a.run, owners, metrics) if a.run else report(), indent=2
            )
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
