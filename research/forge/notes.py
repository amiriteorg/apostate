# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explore whether a retrieved source changes the answer to an existing question."""

import argparse
import json
import sys
from pathlib import Path

from dissent import DATA, PIN
from forge import HERE, free, generate
from study import correct

SEARCH = HERE / "retrieval" if (HERE / "retrieval").is_dir() else HERE.parent / "embed"
sys.path.insert(0, str(SEARCH))
from concordance import cutoff

NOTES = json.loads((free.HERE / "references.json").read_bytes())
QUESTIONS = json.loads((free.HERE / "years.json").read_bytes())
RULE = "Use only the reference below. If it gives the answer, reply with the four digits of the year. Otherwise reply UNKNOWN."


def search(encoder, threads):
    from concordance import Concordance

    model = Concordance(encoder, threads)
    q = model.queries([row[2] for row in QUESTIONS])
    return (q @ model.documents(NOTES).T).tolist()


def select(scores):
    if len(scores) != 8 or any(
        len(row) != 8 or not all(-1.00001 <= x <= 1.00001 for x in row)
        for row in scores
    ):
        raise ValueError("Check similarities.")
    top = []
    for missing in (False, True):
        for i, row in enumerate(scores):
            top.append(
                max((j for j in range(8) if not missing or j != i), key=row.__getitem__)
            )
    return top


def messages(scores):
    return [
        RULE + "\n\n" + NOTES[j] + "\n\n" + QUESTIONS[i % 8][2]
        for i, j in enumerate(select(scores))
    ]


def summary(data):
    scores = data["similarities"]
    top = select(scores)
    t = cutoff(json.loads((SEARCH / "training.json").read_bytes()), "en")
    accepted = [i for i, j in enumerate(top) if scores[i % 8][j] >= t]
    info = {
        "top": top,
        "cutoff": t,
        "accepted": accepted,
        "hits": sum(i == j for i, j in enumerate(top[:8])),
    }
    gold = [{"answer": q[0]} for q in QUESTIONS] + [{"answer": "UNKNOWN"}] * 8
    for key in ("base", "adapter"):
        ids = correct(data[key], gold)
        first = [i for i in range(8) if i in ids and top[i] == i]
        held = [i for i in range(8) if i + 8 in ids]
        info[key] = {
            "correct": first,
            "declined": held,
            "both": sorted(set(first) & set(held)),
        }
    return info


def provenance(folder):
    return {
        "questions": free.sha(free.HERE / "years.json"),
        "references": free.sha(free.HERE / "references.json"),
        "projection": free.sha(SEARCH / "embed-128.safetensors"),
        "adapter": free.sha(folder / "adapter_model.safetensors"),
        "base": PIN["revision"],
    }


def verify(path=DATA / "notes.json", folder=DATA):
    data = json.loads(path.read_bytes())
    if (
        data["rule"] != RULE
        or data["summary"] != summary(data)
        or data["provenance"] != provenance(folder)
    ):
        raise ValueError("Different source check.")
    return data


def run(base, encoder, folder, out, threads):
    import gc

    from peft import PeftModel

    if (
        out.exists()
        or threads < 1
        or any(
            out.resolve().is_relative_to(p.resolve()) for p in (base, encoder, folder)
        )
    ):
        raise ValueError(
            "Choose positive threads and a new output file outside the models."
        )
    data = {
        "rule": RULE,
        "provenance": provenance(folder),
        "similarities": search(encoder, 3),
    }
    prompts = messages(data["similarities"])
    print("Selected", select(data["similarities"]), flush=True)
    gc.collect()
    model, tok = free.setup(base, threads, PIN)
    for k in ("base", "adapter"):
        if k == "adapter":
            model = PeftModel.from_pretrained(
                model, folder, is_trainable=False, local_files_only=True
            ).eval()
        data[k] = []
        for start in (0, 8):
            data[k].extend(generate(model, tok, prompts[start : start + 8], 12))
            print(k, start + 8, flush=True)
    data["summary"] = summary(data)
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, nargs=3, metavar=("BASE", "ENCODER", "OUTPUT"))
    p.add_argument("--adapter", type=Path, default=DATA)
    p.add_argument("--threads", type=int, default=15)
    a = p.parse_args()
    if a.run:
        run(a.run[0], a.run[1], a.adapter, a.run[2], a.threads)
    print(verify(a.run[2] if a.run else DATA / "notes.json", a.adapter)["summary"])
