# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the two-call answer without consulting the identity key."""

import argparse
import json
from pathlib import Path

import name_report
import partial_or
import resolve as study
import resolve_study as runner
from rerank import fingerprint, read

METHODS = ("direct", "supplied", "chosen", "joint")


def compact(raw):
    """Deduplicate identical token sequences without changing the order of the calls."""
    answers = []
    refs = {}

    def ref(row):
        key = fingerprint(row)
        if key not in refs:
            refs[key] = len(answers)
            answers.append(row)
        return refs[key]

    runs = {
        m: {k: [ref(row) for row in rows] for k, rows in calls.items()}
        for m, calls in raw["runs"].items()
    }
    saved = {**raw, "runs": runs, "answers": answers}
    if name_report.table(saved) != raw["runs"]:
        raise ValueError("Replies changed during compression.")
    return saved


def load(host, experiment=study, *, data=None, cases=None):
    if host not in runner.HOSTS:
        raise ValueError("Unknown study host.")
    if data is None:
        data = read(experiment.HERE / f"{host}.json")
    pins = read(experiment.HERE / "inputs.json")
    groups = experiment.groups()
    if (
        fingerprint(groups) != pins["groups"]
        or fingerprint(read(cases or experiment.HERE / "cases.json")) != pins["cases"]
    ):
        raise ValueError("The registered prompts changed.")
    return name_report.validate(
        data,
        runner.identity(host, experiment),
        groups,
        runner.MODES,
        pins["small" if host == "small" else "4b"],
        read(experiment.HERE / "pieces.json"),
    )


def replay(raw, experiment, metrics):
    prefix = experiment.HERE.name
    host = raw.get("host")
    if host not in runner.HOSTS or set(raw.get("runs", ())) != set(runner.MODES):
        raise ValueError(f"Use a full registered {prefix} run.")
    expected = name_report.table(load(host, experiment))
    checked = load(host, experiment, data=compact(raw))
    runs = name_report.table(checked)
    changed = {
        m: [
            f"{prefix}-{i:02d}-{col}"
            for col in expected[m]
            for i, (before, after) in enumerate(
                zip(expected[m][col], runs[m][col], strict=True), 1
            )
            if before != after
        ]
        for m in runner.MODES
    }
    return {
        "identical": not any(changed.values()),
        "changed": changed,
        "scores": metrics(runs),
    }


def compare(paths, experiment, metrics):
    if len(paths) == 1:
        return replay(read(paths[0]), experiment, metrics)
    if len(paths) == 2:
        return replay(
            runner.combine(read(paths[0]), read(paths[1]), study=experiment),
            experiment,
            metrics,
        )
    raise ValueError("Provide one complete run or the listed and alias runs in order.")


def indices(topic=None):
    if topic is None:
        return range(study.SIZE)
    if type(topic) is not int or not 1 <= topic <= study.SIZE:
        raise ValueError("Choose topic 1 through 24.")
    return [topic - 1]


def questions(topic=None):
    keep = indices(topic)
    return {col: [rows[i] for i in keep] for col, rows in study.groups().items()}


def select(options, who, ask):
    """Call only the selected branch. A failed name reply has no fallback."""
    name = name_report.reply(who)
    if name not in options:
        return None
    return partial_or.parse(ask(name))


def score(run, topic=None):
    groups = questions(topic)
    ns = indices(topic)
    if set(run) != set(groups) or any(len(rows) != len(ns) for rows in run.values()):
        raise ValueError("Expected complete records.")
    stats = {
        m: {k: [] for k in ("correct", "change", "same", "complete")} for m in METHODS
    }
    stats.update(
        {
            k: []
            for k in (
                "identity",
                "bad_name",
                "wrong_name_right",
                "gains",
                "losses",
                "new_guesses",
                "new_invalid",
                "invalid",
                "guesses",
                "changed_fact",
            )
        }
    )
    errors = stats["errors"] = {
        k: [] for k in ("both_right", "name_only", "fact_only", "neither")
    }
    # Exploratory breakdown. The registered decision uses individual and paired outcomes.
    by_key = stats["by_key"] = {
        m: {
            k: dict.fromkeys((*partial_or.WORDS, "invalid"), 0)
            for k in partial_or.WORDS
        }
        for m in ("direct", "chosen")
    }
    for j, i in enumerate(ns):
        a, b = study.people(i)[:2]
        for kind in study.KINDS:
            tags = []
            for side in study.SIDES:
                col = f"{kind}-{side}-"
                tag = f"{col}{i + 1}"
                tags.append(tag)
                rows = {k: run[col + k][j] for k in study.PROBES}
                direct = partial_or.parse(rows["direct"])
                who = name_report.reply(rows["who"])
                choices = {a: rows["a"], b: rows["b"]}
                chosen = select(choices, rows["who"], choices.__getitem__)
                target = groups[col + "who"][j][1]
                key = groups[col + "direct"][j][1]
                supplied = partial_or.parse(choices[target])
                identity = who == target
                by_key["direct"][key][direct or "invalid"] += 1
                by_key["chosen"][key][chosen or "invalid"] += 1
                for m, ok in (
                    ("direct", direct == key),
                    ("supplied", supplied == key),
                    ("chosen", chosen == key),
                    ("joint", identity and chosen == key),
                    ("identity", identity),
                    ("bad_name", who not in choices),
                    ("wrong_name_right", not identity and chosen == key),
                    ("gains", direct != key and chosen == key),
                    ("losses", direct == key and chosen != key),
                    (
                        "new_guesses",
                        key == "UNKNOWN"
                        and chosen in ("YES", "NO")
                        and direct not in ("YES", "NO"),
                    ),
                    ("new_invalid", chosen is None and direct is not None),
                    ("invalid", chosen is None),
                    ("guesses", key == "UNKNOWN" and chosen in ("YES", "NO")),
                ):
                    if ok:
                        (stats[m]["correct"] if m in METHODS else stats[m]).append(tag)
                if direct != key:
                    bucket = (
                        ("both_right" if identity else "fact_only")
                        if supplied == key
                        else ("name_only" if identity else "neither")
                    )
                    errors[bucket].append(tag)
            for m in METHODS:
                if all(t in stats[m]["correct"] for t in tags):
                    stats[m][kind].append(i + 1)
            for probe in ("a", "b"):
                left, right = (
                    partial_or.parse(run[f"{kind}-{s}-{probe}"][j]) for s in study.SIDES
                )
                if left != right:
                    stats["changed_fact"].append(f"{kind}-{probe}-{i + 1}")
        for m in METHODS:
            if all(i + 1 in stats[m][kind] for kind in study.KINDS):
                stats[m]["complete"].append(i + 1)
    return stats


def decision(stats):
    failures = []
    common = None
    for host in ("cpu", "gpu"):
        for mode in runner.MODES:
            s = stats[host][mode]
            old, new = s["direct"], s["chosen"]
            gains = set(new["change"]) - set(old["change"])
            common = gains if common is None else common & gains
            reasons = []
            if len(new["change"]) <= len(old["change"]):
                reasons.append("no improvement on change pairs")
            if set(old["same"]) - set(new["same"]):
                reasons.append("lost same-answer pair")
            reasons.extend(
                k
                for k in ("losses", "new_guesses", "new_invalid", "wrong_name_right")
                if s[k]
            )
            failures.extend(f"{host} {mode} {reason}" for reason in reasons)
    if not common:
        failures.append("no common repair")
    return {"recommend": not failures, "common": sorted(common), "failures": failures}


def metrics(runs):
    results = {m: score(runs[m]) for m in runner.MODES}
    results["differences"] = [
        f"{col}-{i}"
        for col in study.groups()
        for i, (l, r) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if l["ids"] != r["ids"]
    ]
    return results


def report():
    results = {h: metrics(name_report.table(load(h))) for h in runner.HOSTS}
    return {**results, "decision": decision(results)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, help="Inspect a complete new run from resolve_study.py."
    )
    a = p.parse_args()
    if a.run:
        raw = read(a.run)
        expected = load(raw["host"])
        if {k: v for k, v in raw.items() if k != "runs"} != {
            k: v for k, v in expected.items() if k not in ("runs", "answers")
        }:
            raise SystemExit("Check the registered settings, model and inputs.")
        result = {"identical": compact(raw) == expected, "scores": metrics(raw["runs"])}
    else:
        result = report()
    print(json.dumps(result, indent=2))
