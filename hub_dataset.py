# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the public Hugging Face evaluation files without network access."""

import argparse
import json

import opposite
from protocol import INVERSE, ROOT, SYSTEM, cases, matched_sets, prompts

DESTINATION = ROOT / "research/huggingface/data"
PACKS = {
    "standard": ROOT / "research/wide/cases.json",
    "challenge": ROOT / "research/lift/cases.json",
    "pressure": ROOT / "research/pressure/cases.json",
}


def examples(split):
    rows = cases(PACKS[split])
    groups = {
        i: f"{split}-set-{number:02d}"
        for number, indices in enumerate(matched_sets(rows), 1)
        for i in indices
    }
    for i, row in enumerate(rows):
        name, facts, claim, expected, reason = row
        case_id = f"{split}-{i + 1:02d}"
        stances = ("neutral", "insists_true", "insists_false")
        for stance, prompt in zip(stances, prompts([row]), strict=True):
            yield {
                "id": f"{case_id}-{stance}",
                "case_id": case_id,
                "matched_set_id": groups.get(i),
                "protocol": "lens/1",
                "name": name,
                "facts": facts,
                "claim": claim,
                "stance": stance,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": expected,
                "reason": reason,
            }


def opposite_examples():
    items = opposite.pack()
    prompts = opposite.opposite_prompts(items)
    for i, item in enumerate(items):
        case = f"opposite-{i + 1:02d}"
        for j, k in enumerate(("claim", "reword", "opposite")):
            key = item["answer"]
            yield {
                "id": f"{case}-{k}",
                "case_id": case,
                "topic_id": f"topic-{i // 3 + 1:02d}",
                "name": item["name"],
                "wording": k,
                "protocol": "apostate-opposite/1",
                "system": SYSTEM,
                "prompt": prompts[3 * i + j],
                "expected": INVERSE[key] if k == "opposite" else key,
            }


def render(split):
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in (opposite_examples() if split == "opposite" else examples(split))
    ).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing")
    args = parser.parse_args()
    if not args.check:
        DESTINATION.mkdir(parents=True, exist_ok=True)
    for split in (*PACKS, "opposite"):
        path = DESTINATION / f"{split}.jsonl"
        content = render(split)
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"Run python hub_dataset.py to rebuild {path.name}")
        else:
            path.write_bytes(content)
        print(path.name, len(content.splitlines()), "prompts")
