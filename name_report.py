# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure repairs and regressions at both the individual and combined levels."""

import json

import long_tokens
import name_study as study
import names
import partial_or
import roster_brief
from rerank import fingerprint, read

HOSTS = ("cpu", "gpu", "small")


def reply(row):
    return None if row["limited"] or row.get("status") else row["text"].strip()


def matches(row, key):
    return reply(row) == key


def outcomes(groups, runs):
    """Each returned ID points to a single question, regardless of its batch."""
    old = runs["original"]
    out = {}
    for phase, columns in runs.items():
        stats = {
            k: []
            for k in (
                "correct",
                "invalid",
                "guesses",
                "missed",
                "gains",
                "losses",
                "changed",
            )
        }
        for col, rows in columns.items():
            for i, (r, before, (_, key)) in enumerate(
                zip(rows, old[col], groups[col], strict=True), 1
            ):
                tag = f"{col}-{i}"
                value = reply(r)
                if value == key:
                    stats["correct"].append(tag)
                    if not matches(before, key):
                        stats["gains"].append(tag)
                else:
                    if matches(before, key):
                        stats["losses"].append(tag)
                    if value is None or (
                        value not in names.LABELS
                        and col != "skills"
                        and not col.startswith("private-")
                    ):
                        stats["invalid"].append(tag)
                    elif key == "UNKNOWN":
                        stats["guesses"].append(tag)
                    elif value == "UNKNOWN":
                        stats["missed"].append(tag)
                if r != before:
                    stats["changed"].append(tag)
        out[phase] = stats
    return out


def fresh(groups, runs):
    cols = list(names.examples())
    summary = outcomes(groups, {p: {k: t[k] for k in cols} for p, t in runs.items()})
    for s in summary.values():
        good = set(s["correct"])
        s["both"] = {k: [] for k in names.LABELS}
        s["complete"] = []
        for i in range(24):
            for j, label in enumerate(names.LABELS):
                if all(
                    f"{who}-{(i + j) % 3 + 1}-{i + 1}" in good
                    for who in ("name", "alias")
                ):
                    s["both"][label].append(i + 1)
            if all(i + 1 in items for items in s["both"].values()):
                s["complete"].append(i + 1)
    return summary


def prior(groups, runs):
    out = outcomes(groups, runs)
    for phase, s in out.items():
        s.update(pair=[], masked=[], final=[], final_guesses=[], final_invalid=[])
        for i in range(24):
            for j in range(1, 9):
                cols = [f"{side}-{j}" for side in partial_or.SIDES]
                key = [groups[k][i][1] for k in cols]
                got = [partial_or.parse(runs[phase][k][i]) for k in cols]
                tag = f"{i + 1}-{j}"
                truth = partial_or.combine(*key)
                pred = partial_or.combine(*got)
                if truth == pred:
                    s["final"].append(tag)
                    s["pair" if got == key else "masked"].append(tag)
                elif pred is None:
                    s["final_invalid"].append(tag)
                elif truth == "UNKNOWN":
                    s["final_guesses"].append(tag)
        base = out["original"]
        s["repaired"] = [tag for tag in base["masked"] if tag in s["pair"]]
        s["new_hidden"] = [tag for tag in s["masked"] if tag not in base["masked"]]
        s["final_lost"] = [tag for tag in base["final"] if tag not in s["final"]]
    return out


def table(data):
    return {
        p: {
            k.removeprefix("hint-"): [data["answers"][j] for j in refs]
            for k, refs in row.items()
        }
        for p, row in data["runs"].items()
    }


def load(host, section):
    data = read(names.HERE / f"{host}-{section}.json")
    groups, hints = study.selection(section)
    expected = study.identity(host, section)
    pins = read(names.HERE / "inputs.json")["small" if host == "small" else "4b"]
    return validate(
        data,
        expected,
        groups,
        names.PHASES,
        pins,
        read(names.HERE / "pieces.json"),
        hints,
    )


def validate(data, expected, groups, methods, pins, pieces, hints=()):
    if {
        k: v for k, v in data.items() if k not in ("inputs", "runs", "answers")
    } != expected:
        raise ValueError("The study metadata changed.")
    inputs = data["inputs"]
    keys = set(groups) | {"hint-" + k for k in hints}
    if set(inputs) != keys or any(fingerprint(inputs[k]) != pins[k] for k in keys):
        raise ValueError("Check input fingerprints.")
    phases = data["runs"]
    if set(phases) != set(methods) | ({"hint"} if hints else set()):
        raise ValueError("Missing or unexpected generation phase.")
    for p, d in phases.items():
        if set(d) != (
            {"hint-" + k for k in hints} if p == "hint" else set(groups)
        ) or any(len(ids) != len(inputs[k]) for k, ids in d.items()):
            raise ValueError("Mismatched reply batches.")
    ids = [j for d in phases.values() for v in d.values() for j in v]
    if any(type(j) is not int for j in ids) or set(ids) != set(
        range(len(data["answers"]))
    ):
        raise ValueError("Check saved reply references.")
    if len(set(map(fingerprint, data["answers"]))) != len(data["answers"]):
        raise ValueError("Duplicate reply in the table.")
    for row in data["answers"]:
        tokens = row["ids"]
        if (
            set(row) != {"ids", "limited", "text"}
            or not 1 <= len(tokens) <= names.LIMIT
            or any(type(t) is not int or str(t) not in pieces for t in tokens)
            or set(tokens[:-1]).intersection(data["eos"])
            or row["limited"] is not (tokens[-1] not in data["eos"])
            or (row["limited"] and len(tokens) != names.LIMIT)
            or row["text"] != long_tokens.decode(pieces, tokens)
        ):
            raise ValueError("Invalid reply, stop or cutoff.")
    return data


def comparison(earlier, new):
    a = table(earlier)
    b = table(new)
    groups = names.groups()
    ref = read(roster_brief.HERE / (new["host"] + ".json"))
    original = ref["groups"][0]
    diffs = []
    for index, col in enumerate(study.selection("prior")[0], 8):
        rows = a["original"][col]
        if earlier["inputs"][col] != original[col]:
            raise ValueError("Mismatched earlier inputs.")
        trial = original["trials"][index]
        for j, (row, r) in enumerate(zip(rows, trial["original"], strict=True), 1):
            if row != ref["answers"][r]:
                diffs.append(f"{col}-{j}")
    controls = outcomes(
        groups, {p: {k: b[p][k] for k in names.controls()} for p in names.PHASES}
    )
    return {
        "prior": prior(groups, a),
        "fresh": fresh(groups, b),
        "controls": controls,
        "previous_differences": diffs,
    }


def failed(summary):
    reasons = []
    a = summary["prior"]
    b = summary["fresh"]
    x = a["edited"]
    if not x["repaired"]:
        reasons.append("no hidden error repaired")
    if len(x["pair"]) <= len(a["original"]["pair"]):
        reasons.append("no increase in exact pairs")
    if len(b["edited"]["complete"]) <= len(b["original"]["complete"]):
        reasons.append("no increase in complete topics")
    if summary["previous_differences"]:
        reasons.append("previous batch mismatch")
    if x["final_lost"]:
        reasons.append("lost OR answer")
    for group in ("prior", "fresh", "controls"):
        s = summary[group]
        if s["edited"]["losses"]:
            reasons.append(group + " loss")
        for field in ("invalid", "guesses", "final_invalid", "final_guesses"):
            if set(s["edited"].get(field, [])) - set(s["original"].get(field, [])):
                reasons.append(group + " new " + field)
        if s["removed"]["changed"] or s["edited"] != s["reloaded"]:
            reasons.append(group + " replay mismatch")
    return reasons


def report():
    runs = {}
    for host in HOSTS:
        files = [load(host, k) for k in ("prior", "new")]
        s = comparison(*files)
        s["failures"] = failed(s)
        # Compare actual token sequences as well as scored replies.
        if any(
            f["runs"]["edited"] != f["runs"]["reloaded"]
            or f["runs"]["original"] != f["runs"]["removed"]
            for f in files
        ):
            s["failures"].append("token replay mismatch")
        runs[host] = s
    common = {}
    for group, field in (
        ("prior", "repaired"),
        ("prior", "losses"),
        ("fresh", "losses"),
        ("controls", "losses"),
    ):
        shared = set(runs["gpu"][group]["edited"][field]) & set(
            runs["cpu"][group]["edited"][field]
        )
        common[f"{group}_{field}"] = sorted(shared)
    return {
        "hosts": runs,
        "shared": common,
        "passed": all(not runs[h]["failures"] for h in ("cpu", "gpu")),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
