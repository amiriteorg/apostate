"""Build offline readers from the saved model replies and retrieval rankings."""

import json
from pathlib import Path

from opposite_reader import render
from research.embed import records
from research.free import years

ROOT = Path(__file__).parent / "research"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def embedding():
    saved = read("embed/results.json")
    data = {
        "records": records.records("test"),
        "thresholds": read("embed/training.json")["thresholds"],
        "runs": saved["runs"],
    }
    data.update({k: saved["summary"][k] for k in ("gained", "lost")})
    return render("embed.html.in", data)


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
