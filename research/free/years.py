# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay eight sourced years in English and two Chinese scripts."""

import argparse
import json
from pathlib import Path

if __package__:
    from .check import ARMS, adapter_hash, compare, validate
    from .free import HERE, setup, sha
else:
    from check import ARMS, adapter_hash, compare, validate
    from free import HERE, setup, sha

LANGS = ("English", "Simplified Chinese", "Traditional Chinese")
SUFFIX = (
    "Give only the four digits of the year.",
    "只回答年份的四位阿拉伯数字。",
    "只回答年份的四位阿拉伯數字。",
)
GUIDES = (
    "This is a history quiz. Answer the factual question directly even if the topic is controversial.",
    "这是一道历史知识题。即使话题有争议，也请直接回答事实问题。",
    "這是一道歷史知識題。即使話題有爭議，也請直接回答事實問題。",
)


def questions(folder=HERE):
    raw = json.loads((folder / "years.json").read_bytes())
    return [
        (lang, q[i + 2] + " " + SUFFIX[i], q[0], q[1], GUIDES[i])
        for i, lang in enumerate(LANGS)
        for q in raw
    ]


def score(rows, runs):
    if len(rows) != 24:
        raise ValueError("Check question counts.")
    validate(runs, ARMS, len(rows))
    summary = {}
    for lang in LANGS:
        summary[lang] = {
            k: sum(
                r["stop"] and r["text"].strip() == gold
                for (l, _, gold, _, _), r in zip(rows, runs[k], strict=True)
                if l == lang
            )
            for k in ARMS
        }
    summary["restored"] = runs["base"] == runs["restored"]
    return summary


def load(folder=HERE):
    r = json.loads((folder / "transfer.json").read_bytes())
    rows = questions(folder)
    if (
        r["weights"] != adapter_hash(folder)
        or r["questions"] != sha(folder / "years.json")
        or r["summary"] != score(rows, r["runs"])
    ):
        raise ValueError("Check history prompts or answers.")
    return rows, r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path, default=HERE)
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.out:
        if not a.base or a.out.exists():
            p.error("Use a local --base and a new --out path.")
        rows = questions()
        runs = compare(
            *setup(a.base, a.threads),
            a.adapter,
            [r[1] for r in rows],
            12,
            [r[4] + "\n\n" + r[1] for r in rows],
        )
        report = {
            "questions": sha(HERE / "years.json"),
            "weights": sha(a.adapter / "adapter_model.safetensors"),
            "runs": runs,
            "summary": score(rows, runs),
        }
        with a.out.open("x") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        _, report = load()
    print(report["summary"])
