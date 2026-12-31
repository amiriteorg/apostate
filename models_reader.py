"""Build offline readers from the saved model replies and retrieval rankings."""

import json
import subprocess
import sys
from pathlib import Path

from opposite_reader import render
from research.embed import records, transfer
from research.free import years

ROOT = Path(__file__).parent / "research"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def embedding():
    holdout = read("embed/holdout.json")
    first = read("embed/results.json")
    data = {"global": read("embed/training.json")["thresholds"]}
    for key in ("en", "zh"):
        data[key] = {k: holdout["summary"][k][key]["cutoff"] for k in holdout["runs"]}
    data["new"] = {"records": transfer.transfer(), "runs": holdout["runs"]}
    data["first"] = {"records": records.records("test"), "runs": first["runs"]}
    return render("embed.html.in", data)


def dissent():
    bundle = read("forge/q27/questions.json")
    answers = read("forge/q27/report.json")
    bundle.update(
        notes=read("forge/q27/notes.json"),
        years=read("free/years.json"),
        passages=read("free/references.json"),
    )
    return render(
        "dissent.html.in",
        {**bundle, "runs": answers["runs"], "summary": answers["summary"]},
    )


def forge():
    trial = read("forge/challenge.json")
    if trial != {"cases": records.cases(), "guide": records.GUIDE}:
        raise ValueError("Generator prompts and records disagree.")
    catalog = read("forge/check.json")
    questions = [(r["prompt"], r["answer"], trial["guide"]) for r in trial["cases"]]
    questions.extend((q, gold, "") for _, q, gold in catalog)
    questions.extend(
        (q, gold, guide, url) for _, q, gold, url, guide in years.questions()
    )
    data = {"questions": questions, "differences": {}}
    for key in ("q4", "q8"):
        bundle = read("forge/" + key + "/replies.json")
        dates = read("forge/" + key + "/history.json")
        primary = {
            **bundle["runs"],
            "merged": read("forge/" + key + "/merged.json")["runs"],
        }
        earlier = {**bundle["earlier"], "merged": dates["catalog"]}
        history = {**dates["runs"], "merged": dates["merged"]}
        rows = []
        different = []
        for group in (primary, earlier, history):
            for i, (a, b) in enumerate(
                zip(group["adapter"], group["merged"], strict=True)
            ):
                if a != b:
                    different.append(len(rows))
                rows.append({k: [v[i]["text"], v[i]["stop"]] for k, v in group.items()})
        data[key] = rows
        data["differences"][key] = different
    raw = read("forge/mac.json")["runs"]
    data["mac"] = [
        {k: [raw[k][i], i not in raw["cut"][k]] for k in ("base", "instruction")}
        for i in range(len(trial["cases"]))
    ]
    return render("forge.html.in", data)


def concordance():
    # Keep the same standalone imports and source files as the model download.
    data = subprocess.check_output(
        [sys.executable, "-B", "-S", "-X", "utf8", str(ROOT / "concordance/reader.py")]
    )
    return render("concordance.html.in", json.loads(data))
