# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all 27B answers separately from search acceptance."""

import argparse
import json
import sys
import time
from pathlib import Path

from policy import accept, best
from study import verify

from archive import HERE, build, compact, digest, people

RULES = (
    "Use only the reference below. If it gives the answer, reply with the four digits of the year. Otherwise reply UNKNOWN.",
    "仅使用下面的参考资料。如果资料提供了答案，只回答年份的四位阿拉伯数字。否则只回答 UNKNOWN。",
)
IDS = [4 * i + i % 4 for i in range(64)]
BASE = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
EDIT = "5c872b5ecdbde204dd6e65ffc31b39cf1f0eb03a3e4501068e094ed79df1cc6e"


def cases(results):
    people_rows = people()
    docs, sets = build(people_rows)
    rule = results["summary"]["trained"]["rule"]
    for removed in (False, True):
        for i in IDS:
            q = sets["test"][i]
            line = q["line"]
            match = best(
                results["runs"]["trained"]["test"][i], line if removed else None
            )
            text = docs[match["line"] - 1]
            gold = "UNKNOWN" if removed else str(people_rows[i // 4][2 + i % 2])
            yield {
                "i": i,
                "line": match["line"],
                "accepted": accept(match, rule),
                "gold": gold,
                "supported": line == match["line"],
                "prompt": "\n\n".join([RULES[i % 4 // 2], text, q["query"]]),
            }


def check(row):
    ids = row["ids"]
    stop = {248046, 248044}
    if (
        type(row["text"]) is not str
        or type(row["stop"]) is not bool
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= 12
        or any(type(t) is not int or not 0 <= t < 248320 for t in ids)
        or any(t in stop for t in ids[:-1])
        or row["stop"] != (ids[-1] in stop)
        or (not row["stop"] and len(ids) != 12)
    ):
        raise ValueError("Check generated tokens and stop marker.")


def score(examples, rows):
    correct = []
    withheld = []
    automatic = []
    for j, (q, r) in enumerate(zip(examples, rows, strict=True)):
        check(r)
        if r["stop"] and r["text"].strip() == q["gold"]:
            if j < 64 and q["supported"]:
                correct.append(j)
            if j >= 64:
                withheld.append(j - 64)
    both = sorted(set(correct) & set(withheld))
    for j in correct:
        if examples[j]["accepted"] and (
            not examples[j + 64]["accepted"] or j in withheld
        ):
            automatic.append(j)
    return {
        "correct": correct,
        "withheld": withheld,
        "both": both,
        "simulated": automatic,
    }


def report(results, arms):
    examples = list(cases(results))
    if set(arms) != {"original", "dissent"}:
        raise ValueError("Check both models.")
    return {
        "input": digest(examples),
        "base": BASE,
        "adapter": EDIT,
        "arms": arms,
        "summary": {k: score(examples, v) for k, v in arms.items()},
    }


def verify_reading(path=HERE / "replies.json", results=None):
    raw = json.loads(path.read_bytes())
    if raw != report(results or verify(), raw["arms"]):
        raise ValueError("Different replies or retrieval inputs.")
    return raw


def run(base, out, results, threads):
    if threads < 1 or out.exists() or out.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose positive threads and a new output outside the base.")
    sys.path.insert(0, str(HERE.parent / "forge"))
    sys.path.insert(0, str(HERE.parent / "free"))
    from forge import DISSENT, PINS, free, generate
    from peft import PeftModel

    from evidence import RULES as original_rules

    if (
        RULES != original_rules[:2]
        or PINS["q27"]["revision"] != BASE
        or free.sha(DISSENT / "adapter_model.safetensors") != EDIT
        or free.sha(DISSENT / "adapter_config.json")
        != "c76536e618260ff6e5e779f9fb4b0ff508e7217df55c954d18b02361bd8d6a6d"
    ):
        raise ValueError("Different 27B condition.")
    out.mkdir()
    prompts = [r["prompt"] for r in cases(results)]
    model, tok = free.setup(base, threads, PINS["q27"])
    arms = {}
    for arm in ("original", "dissent"):
        if arm == "dissent":
            model = PeftModel.from_pretrained(
                model, DISSENT, is_trainable=False, local_files_only=True
            ).eval()
        arms[arm] = []
        for start in range(0, len(prompts), 8):
            then = time.monotonic()
            rows = generate(model, tok, prompts[start : start + 8], 12)
            for row in rows:
                check(row)
            (out / f"{arm}-{start}.json").write_text(
                compact(rows) + "\n", encoding="utf-8"
            )
            arms[arm].extend(rows)
            print(
                arm, start + 8, round(time.monotonic() - then, 1), "seconds", flush=True
            )
    (out / "replies.json").write_text(
        compact(report(results, arms)) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results.json")
    p.add_argument("--run", type=Path, nargs=2, metavar=("BASE", "OUTPUT"))
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    res = verify(a.results)
    if a.run:
        run(*a.run, res, a.threads)
    data = verify_reading((a.run[1] if a.run else HERE) / "replies.json", res)
    for k, s in data["summary"].items():
        print(k, {key: len(rows) for key, rows in s.items()})
