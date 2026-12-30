# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare record and question changes with the edit off and on."""

import argparse
import json
from pathlib import Path

import cross
import name_report
import scope_report as base
from rerank import fingerprint, read


def items():
    """Only add prompt texts not already in the scope export."""
    for cell in cross.CELLS[1:]:
        for col, group in cross.groups(cell).items():
            for i, row in enumerate(group, 1):
                if row["edit"]:
                    tag = row["id"]
                    yield {
                        "id": f"cross-{cell}-{tag}",
                        "case_id": "scope-" + tag.split("-")[1],
                        "request_id": tag,
                        "cell": cell,
                        "batch": col,
                        "row": i,
                        "protocol": cross.FORMAT,
                        "system": cross.scope.SYSTEM,
                        "prompt": row["prompt"],
                        "expected": row["expected"],
                    }


def load(host, cell):
    if cell in cross.REUSE:
        data = base.load(host, cross.REUSE[cell])
    else:
        data = read(cross.HERE / f"{cell}-{host}.json")
        data["runs"] = name_report.table(data)
        del data["answers"]
    if data["settings"]["device"] != {"cpu": "cpu", "gpu": "cuda"}[host]:
        raise ValueError("Wrong device.")
    return data


def measure(cell, data):
    if cell in cross.REUSE:
        base.measure(data)
    else:
        pin = read(cross.HERE / "inputs.json")[cell]
        if (
            data["format"] != cross.FORMAT
            or data["cell"] != cell
            or data["system"] != cross.scope.SYSTEM
            or any(data[k] != v for k, v in pin.items())
            or set(data["runs"]) != set(cross.ARMS)
            or fingerprint(cross.groups(cell)) != pin["questions"]
        ):
            raise ValueError("Changed inputs or passes.")
    runs = {k: data["runs"][k] for k in cross.ARMS}
    result = base.analyze(cross.groups(cell), runs, cross.ARMS)
    # The earlier study used a different decision rule across templates.
    for change in result["changes"].values():
        del change["transfer"], change["better_templates"]
    return result


def compare(cells, arm):
    """Report all changed complete questions, including losses at unchanged totals."""
    passed = {cell: set(v["scores"][arm]["complete"]) for cell, v in cells.items()}

    def diff(a, b):
        return {
            "gained": sorted(passed[b] - passed[a]),
            "lost": sorted(passed[a] - passed[b]),
            "net": len(passed[b]) - len(passed[a]),
        }

    return {
        "question": {
            doc: diff(doc + "-local", doc + "-common")
            for doc in ("document", "lines", "headed")
        },
        "record": {
            f"{doc}-{q}": diff("document-" + q, doc + "-" + q)
            for doc in ("lines", "headed")
            for q in ("local", "common")
        },
        # Descriptive follow-up. This count does not enter the decision.
        "only_both": {
            doc: sorted(
                passed[doc + "-common"]
                - passed[doc + "-local"]
                - passed["document-common"]
                - passed["document-local"]
            )
            for doc in ("lines", "headed")
        },
    }


def preference(hosts, arm):
    choices = set()
    for result in hosts.values():
        if not result["isolated"]:
            return "withheld"
        count = {
            k: len(cell["scores"][arm]["complete"])
            for k, cell in result["cells"].items()
        }
        start = count["document-local"]
        question = count["document-common"]
        records = (count["lines-local"], count["headed-local"])
        if min(records) > max(start, question):
            choices.add("record")
        elif question > max(start, *records):
            choices.add("question")
        else:
            choices.add("mixed")
    return choices.pop() if len(choices) == 1 else "mixed"


def analyze(host):
    cells = {}
    shifts = {}
    isolated = True
    for cell in cross.CELLS:
        data = load(host, cell)
        result = measure(cell, data)
        cells[cell] = result
        restored = result["changes"]["restored"]
        if (
            result["changes"]["selected"]["changed_controls"]
            or restored["changed_names"]
            or restored["changed_controls"]
        ):
            isolated = False
        rows = cross.groups(cell)
        controls = [r["id"] for group in rows.values() for r in group if not r["edit"]]
        before = base.flatten(rows, data["runs"]["original"])
        if cell == "document-local":
            original = before
        shifts[cell] = base.changed(original, before, controls)
    net = {
        k: len(v["scores"]["selected"]["complete"])
        - len(v["scores"]["original"]["complete"])
        for k, v in cells.items()
    }
    return {
        "cells": cells,
        "isolated": isolated,
        "baseline_control_changes": shifts,
        "edit_net": net,
        "contrasts": {arm: compare(cells, arm) for arm in ("original", "selected")},
    }


def report():
    hosts = {h: analyze(h) for h in base.HOSTS}
    return {
        **hosts,
        "decision": {arm: preference(hosts, arm) for arm in ("original", "selected")},
    }


def brief(data):
    print("Complete questions out of 24. Original / selected")
    print(f"{'Record and question':<22} {'Ryzen':>9} {'Laptop':>9}")
    for cell in cross.CELLS:
        line = f"{cell:<22}"
        for host in base.HOSTS:
            scores = data[host]["cells"][cell]["scores"]
            pair = " / ".join(
                str(len(scores[k]["complete"])) for k in ("original", "selected")
            )
            line += f" {pair:>9}"
        print(line)
    for arm, choice in data["decision"].items():
        print(f"Single change on {arm} pass: {choice}")
    for h in base.HOSTS:
        drift = sum(map(len, data[h]["baseline_control_changes"].values()))
        print(
            f"{h} selection and restoration matched: {data[h]['isolated']}, baseline control changes: {drift}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--brief", action="store_true")
    mode.add_argument(
        "--run", type=Path, help="Score one new combination from cross.py."
    )
    a = p.parse_args()
    if a.brief:
        brief(report())
    else:
        if a.run:
            raw = read(a.run)
            result = measure(raw["cell"], raw)
        else:
            result = report()
        print(json.dumps(result, indent=2))
