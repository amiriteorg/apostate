# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare looking up a source once with judging each claim separately."""

import argparse
import json
from pathlib import Path

import absence
import brief_rows
import name_report
import partial_or
import resolve_report as base
import resolve_study as runner
import rows
from rerank import read

METHODS = ("direct", "index", "before", "after", "gate")
LOOKUPS = rows.PROBES[:5]
COSTS = ("losses", "new_invalid", "new_guesses")


def load(host):
    return base.load(host, rows)


def predictions(replies, labels, claims):
    """No names or keys are available to the decision step."""
    direct = [partial_or.parse(replies["direct" + j]) for j in "12"]
    picks = {}
    for probe in LOOKUPS:
        allowed = ("YES", "NO") if probe == "any" else ("1", "2", "NONE")
        word = name_report.reply(replies[probe])
        picks[probe] = word if word in allowed else None
    gate = (
        direct
        if picks["any"] == "YES"
        else ["UNKNOWN" if picks["any"] == "NO" else None] * 2
    )
    answers = {"direct": direct, "gate": gate}
    for method in ("index", "before", "after"):
        answers[method] = [
            rows.verdict(
                picks[method + str(j) if method == "after" else method], labels, claim
            )
            for j, claim in enumerate(claims, 1)
        ]
    return picks, answers


def score(run, topic=None, custom=None):
    if custom and topic is not None:
        raise ValueError("Choose either a topic or a personal case.")
    cases = [custom] if custom else read(rows.HERE / "cases.json")
    indices = base.indices(1 if custom else topic)
    if set(run) != set(rows.groups()) or any(
        len(col) != len(indices) for col in run.values()
    ):
        raise ValueError("Provide seven replies for every record and name.")
    stats = {
        p + "_row": {
            k: [] for k in ("correct", "invented", "missed", "wrong", "invalid")
        }
        for p in LOOKUPS
    }
    stats.update(switches=[], follows=[], skipped=[])
    for method in METHODS:
        stats[method] = {
            k: []
            for k in (
                "correct",
                "invalid",
                "guesses",
                "listed",
                "alias",
                "present",
                "missing",
                "complete",
            )
        }
    for pos, i in enumerate(indices):
        for state in rows.STATES:
            row = rows.record(i, cases[i], state)
            keys = rows.answers(row)
            for side in rows.SIDES:
                tag = f"{i + 1}-{side}-{state}"
                replies = {
                    p: run[rows.column(i, state, side, p)][pos] for p in rows.PROBES
                }
                choices, answers = predictions(replies, row["labels"], row["claims"])
                for p, actual in choices.items():
                    if actual is None:
                        kind = "invalid"
                    elif actual == keys[p]:
                        kind = "correct"
                    elif state == "missing":
                        kind = "invented"
                    elif actual in ("NONE", "NO"):
                        kind = "missed"
                    else:
                        kind = "wrong"
                    stats[p + "_row"][kind].append(tag)
                if choices["any"] != "YES":
                    stats["skipped"].append(tag)
                a, b = choices["after1"], choices["after2"]
                if a and b and a != b:
                    stats["switches"].append(tag)
                    if answers["after"] == ["YES", "YES"]:
                        stats["follows"].append(tag)
                for method, pair in answers.items():
                    counts = stats[method]
                    expected = [keys["direct1"], keys["direct2"]]
                    if pair == expected:
                        counts[side].append(tag)
                        counts[state].append(tag)
                    for j, (out, key) in enumerate(zip(pair, expected, strict=True), 1):
                        item = f"{tag}-{j}"
                        if out == key:
                            counts["correct"].append(item)
                        elif out is None:
                            counts["invalid"].append(item)
                        elif key == "UNKNOWN":
                            counts["guesses"].append(item)
        for method in METHODS:
            counts = stats[method]
            if sum(t.startswith(f"{i + 1}-") for t in counts["correct"]) == 8:
                counts["complete"].append(i + 1)
    direct = stats["direct"]
    for method in METHODS[1:]:
        candidate = stats[method]
        for field, label, old, new in (
            ("correct", "gains", direct, candidate),
            ("correct", "losses", candidate, direct),
            ("invalid", "new_invalid", direct, candidate),
            ("guesses", "new_guesses", direct, candidate),
        ):
            previous = set(old[field])
            candidate[label] = [k for k in new[field] if k not in previous]
    return stats


def metrics(runs):
    result = {mode: score(runs[mode]) for mode in runner.MODES}
    result["differences"] = [
        f"rows-{i:02d}-{col}"
        for col in rows.groups()
        for i, (a, b) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if a["ids"] != b["ids"]
    ]
    return result


def decision(hosts):
    common = set(range(1, rows.SIZE + 1))
    failures = []
    for h in ("cpu", "gpu"):
        for layout in runner.MODES:
            s = hosts[h][layout]
            direct, candidate = s["direct"], s["index"]
            # With two distinct labels a perfect Index pair uniquely identifies its source.
            common.intersection_update(
                set(candidate["complete"]) - set(direct["complete"])
            )
            for side in rows.SIDES:
                if len(candidate[side]) <= len(direct[side]):
                    failures.append(f"{h} {layout} no improvement for {side}")
            for k in COSTS:
                if candidate[k]:
                    failures.append(f"{h} {layout} {k}")
    if not common:
        failures.append("no shared complete repair")
    return {"recommend": not failures, "common": sorted(common), "failures": failures}


def brief_load():
    return base.load("gpu", brief_rows, cases=rows.HERE / "cases.json")


def followup(original, extra):
    """Only substitute the four extra row prompts on the laptop."""
    groups = brief_rows.groups()
    comparisons = {}
    for mode, calls in extra.items():
        first = original[mode]
        delta = {
            k: []
            for k in (
                "cutoffs",
                "now_valid",
                "now_correct",
                "lost",
                "still_cut",
                "new_cut",
            )
        }
        for col, group in groups.items():
            for i, ((_, key), old, new) in enumerate(
                zip(group, first[col], calls[col], strict=True), 1
            ):
                tag = f"rows-{i:02d}-{col}"
                before, after = map(name_report.reply, (old, new))
                if old["limited"]:
                    delta["cutoffs"].append(tag)
                    if after in ("1", "2", "NONE"):
                        delta["now_valid"].append(tag)
                    if after == key:
                        delta["now_correct"].append(tag)
                    if new["limited"]:
                        delta["still_cut"].append(tag)
                elif new["limited"]:
                    delta["new_cut"].append(tag)
                if before == key and after != key:
                    delta["lost"].append(tag)
        scores = score({**first, **calls})
        comparisons[mode] = {
            "changes": delta,
            "scores": {
                k: v
                for k, v in scores.items()
                if k not in ("any_row", "direct", "gate", "skipped")
            },
        }
    return comparisons


def absence_load():
    return base.load("gpu", absence, cases=rows.HERE / "cases.json")


def options(brief, alternatives):
    """Compare missing options with the original wording, retaining every lookup ID."""
    result = {}
    groups = rows.groups()
    for mode, calls in alternatives.items():
        by_word = result[mode] = {}
        for word in ("NONE", *absence.WORDS):
            m = by_word[word] = {
                k: []
                for k in (
                    "present",
                    "missing",
                    "invented",
                    "missed",
                    "wrong",
                    "invalid",
                    "gains",
                    "losses",
                )
            }
            for i in range(rows.SIZE):
                for state in rows.STATES:
                    for side in rows.SIDES:
                        suffix = rows.column(i, state, side, "")
                        tag = f"{i + 1}-{side}-{state}"
                        control = name_report.reply(brief[mode]["index" + suffix][i])
                        pick = (
                            control
                            if word == "NONE"
                            else name_report.reply(calls[word.lower() + suffix][i])
                        )
                        if pick not in ("1", "2", word):
                            category = "invalid"
                        elif state == "missing":
                            category = "missing" if pick == word else "invented"
                        elif pick == word:
                            category = "missed"
                        else:
                            category = (
                                "present"
                                if groups["index" + suffix][i][1] == pick
                                else "wrong"
                            )
                        m[category].append(tag)
            old = by_word["NONE"]
            for state in rows.STATES:
                m["gains"].extend(t for t in m[state] if t not in old[state])
                m["losses"].extend(t for t in old[state] if t not in m[state])
    result["useful"] = [
        word
        for word in absence.WORDS
        if all(
            any(t.endswith("-missing") for t in result[mode][word]["gains"])
            and not any(t.endswith("-present") for t in result[mode][word]["losses"])
            for mode in runner.MODES
        )
    ]
    return result


def report():
    runs = {h: name_report.table(load(h)) for h in runner.HOSTS}
    extra = name_report.table(brief_load())
    results = {h: metrics(v) for h, v in runs.items()}
    return {
        **results,
        "decision": decision(results),
        "brief": followup(runs["gpu"], extra),
        "absence": options(extra, name_report.table(absence_load())),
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
                base.compare(a.run, rows, metrics) if a.run else report(), indent=2
            )
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
