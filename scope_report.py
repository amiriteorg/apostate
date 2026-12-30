# SPDX-License-Identifier: AGPL-3.0-or-later
"""Report the changes to selected requests separately from changes to their neighbors."""

import argparse
import json
from pathlib import Path

import adapter
import name_report
import scope as study
import scope_reference as reference
from protocol import SYSTEM
from rerank import fingerprint, read

HOSTS = ("cpu", "gpu")


def items():
    titles = [r["title"] for r in read(study.HERE / "documents.json")]
    for col, group in study.groups().items():
        for i, r in enumerate(group):
            tag = r["id"]
            for word in ("prompt", "simple") if r["edit"] else ("prompt",):
                yield {
                    "id": f"scope-{tag}-{word}",
                    "request_id": tag,
                    "case_id": "scope-" + tag.split("-")[1],
                    "template": titles[int(col.split("-")[1]) - 1],
                    "batch": col,
                    "row": i + 1,
                    "selected": r["edit"],
                    "wording": word,
                    "protocol": study.FORMAT,
                    "system": SYSTEM,
                    "prompt": r[word],
                    "expected": r["expected"],
                }


def load(host, experiment=study):
    data = read(experiment.HERE / (host + ".json"))
    if host not in HOSTS or data["settings"]["device"] != (
        "cpu" if host == "cpu" else "cuda"
    ):
        raise ValueError("Unexpected device.")
    runs = name_report.table(data)
    del data["answers"]
    return {**data, "runs": runs}


def flatten(groups, grid):
    if set(groups) != set(grid) or any(len(v) != 24 for v in grid.values()):
        raise ValueError("Missing or unexpected request batch.")
    return {
        r["id"]: answer
        for col, rows in groups.items()
        for r, answer in zip(rows, grid[col], strict=True)
    }


def changed(a, b, ids):
    return sorted(k for k in ids if a[k]["ids"] != b[k]["ids"])


def score(replies, keys):
    right = {k for k in keys if name_report.matches(replies[k], keys[k])}
    names = {k for k in keys if k.startswith("name-")}
    invalid = [k for k in names if name_report.reply(replies[k]) not in ("yes", "no")]
    complete = []
    for n in range(1, 25):
        q = f"name-{n:02d}"
        if sum(k.startswith(q + "-") for k in right) == 8:
            complete.append(q)
    return {
        "correct": sorted(right & names),
        "complete": complete,
        "templates": [
            sum(start < n <= start + 4 for n in (int(q[-2:]) for q in complete))
            for start in range(0, 24, 4)
        ],
        "invalid": sorted(invalid),
        "controls": sorted(right - names),
    }


def analyze(groups, runs, arms=study.ARMS):
    if set(runs) != set(arms):
        raise ValueError("Unexpected study passes.")
    replies = {k: flatten(groups, v) for k, v in runs.items()}
    keys = {r["id"]: r["expected"] for g in groups.values() for r in g}
    names = {k for k in keys if k.startswith("name-")}
    scores = {k: score(v, keys) for k, v in replies.items()}
    base = scores["original"]
    changes = {}
    for arm in arms[1:]:
        new = scores[arm]
        d = {}
        for field in ("complete", "correct", "controls", "invalid"):
            a, b = set(base[field]), set(new[field])
            d[field] = {"gained": sorted(b - a), "lost": sorted(a - b)}
        d["changed_names"] = changed(replies["original"], replies[arm], names)
        d["changed_controls"] = changed(
            replies["original"], replies[arm], keys.keys() - names
        )
        d["better_templates"] = sum(
            a < b for a, b in zip(base["templates"], new["templates"], strict=True)
        )
        d["transfer"] = (
            d["better_templates"] >= 4
            and not d["complete"]["lost"]
            and len(new["correct"]) > len(base["correct"])
            and not d["invalid"]["gained"]
        )
        changes[arm] = d
    if "always" not in arms:
        return {"scores": scores, "changes": changes}
    mismatches = changed(replies["selected"], replies["always"], names)
    return {
        "scores": scores,
        "changes": changes,
        "selected_mismatches": mismatches,
        "isolated": not (
            mismatches
            or changes["selected"]["changed_controls"]
            or changes["restored"]["changed_names"]
            or changes["restored"]["changed_controls"]
        ),
    }


def measure(raw):
    experiment = reference if raw["format"] == "apostate-scope-reference/1" else study
    rows = experiment.groups()
    pin = read(experiment.HERE / "inputs.json")
    if (
        raw["format"] not in (study.FORMAT, "apostate-scope-reference/1")
        or raw["system"] != SYSTEM
        or any(raw[k] != v for k, v in pin.items())
        or fingerprint(rows) != pin["questions"]
        or adapter.digest(study.switch.FILE) != pin["edit"]
    ):
        raise ValueError("Changed inputs or readout.")
    return analyze(rows, raw["runs"], experiment.ARMS)


def decision(results):
    cpu, gpu = (results[h]["changes"] for h in HOSTS)
    shared = sorted(
        set(cpu["selected"]["changed_names"]) & set(gpu["selected"]["changed_names"])
    )
    selection = bool(shared) and all(results[h]["isolated"] for h in HOSTS)
    transfer = {}
    for arm in ("selected", "simple"):
        a, b = cpu[arm], gpu[arm]
        transfer[arm] = (
            a["transfer"]
            and b["transfer"]
            and bool(set(a["complete"]["gained"]) & set(b["complete"]["gained"]))
        )
    better = all(
        len(s["scores"]["selected"]["complete"])
        > len(s["scores"]["simple"]["complete"])
        for s in results.values()
    )
    return {
        "selection": selection,
        "shared_changes": shared,
        "transfer": transfer,
        "prefer_edit": selection and transfer["selected"] and better,
    }


def report():
    results = {h: measure(load(h)) for h in HOSTS}
    ref = {h: measure(load(h, reference)) for h in HOSTS}

    def net(v):
        return len(v["scores"]["selected"]["complete"]) - len(
            v["scores"]["original"]["complete"]
        )

    return {
        **results,
        "decision": decision(results),
        "reference": ref,
        "larger_on_reference": all(net(ref[h]) > net(results[h]) for h in HOSTS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, help="Score another registered scope.py run.json."
    )
    a = p.parse_args()
    try:
        print(json.dumps(measure(read(a.run)) if a.run else report(), indent=2))
    except (ValueError, TypeError, OSError, KeyError) as exc:
        p.error(str(exc))
