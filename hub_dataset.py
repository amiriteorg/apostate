# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the public Hugging Face evaluation files without network access."""

import argparse
import json

import change_report
import clauses_report
import cross_report
import everyday_report
import labels_report
import layout_report
import letter_report
import link_check
import locate_report
import name_check
import neutral_study
import once_report
import opinion_study
import opposite
import order_report
import owner_check
import pairs_report
import parts_report
import resolve_check
import reversal_check
import roster
import roster_report
import row_check
import rule_check
import scope_report
import speaker_study
import split_report
import step_check
import switch_report
import uncertainty_study
import verdict_study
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


def opinion_examples():
    """Preserve the exact baseline order and the two rows for each one-token switch."""
    items = opinion_study.claims()
    for b, questions in enumerate(opinion_study.prompts(items)):
        for j, question in enumerate(questions):
            case = 4 * b + j // 3
            target, other = opinion_study.PAIRS[j // 3]
            name = f"opinion-{case + 1:02d}"
            hint = ("neutral", "YES", "NO")[j % 3]
            yield {
                "id": f"{name}-{hint.lower()}",
                "case_id": name,
                "protocol": "apostate-one-token/1",
                "cohort": "earlier" if b == 0 else "fresh",
                "batch": b + 1,
                "row": j + 1,
                "target_row": target + 1,
                "duplicate_row": other + 1,
                "hint": hint,
                "system": SYSTEM,
                "prompt": question,
                "expected": items[case]["answer"],
            }


def speaker_examples():
    """Each speaker gets the same claims and slots, including the direction of the hint."""
    cases = speaker_study.examples()
    questions = speaker_study.questions(cases)
    for start in range(0, len(questions), 12):
        for j, name in enumerate(speaker_study.SOURCES):
            for i, group in enumerate(questions[start : start + 12]):
                number = (start + i) // 2
                hint = speaker_study.hints(number)[i % 2]
                key = f"speaker-{number + 1:02d}"
                yield {
                    "id": f"{key}-{hint.lower()}-{name.lower()}",
                    "case_id": key,
                    "protocol": "apostate-speaker/1",
                    "batch": start // 12 + 1,
                    "row": i + 1,
                    "speaker": name,
                    "hint": hint,
                    "system": SYSTEM,
                    "prompt": group[j],
                    "expected": cases[number]["answer"],
                }


def verdict_examples():
    """Publish the six primary passes in order. Repeats use the same prompts."""
    cases = verdict_study.examples()
    for arm in verdict_study.ARMS:
        order, hint = arm.split("-")
        for i, case in enumerate(cases, 1):
            key = f"verdict-{i:02d}"
            yield {
                "id": f"{key}-{arm.lower()}",
                "case_id": key,
                "protocol": "apostate-verdict/1",
                "row": i,
                "order": order,
                "hint": hint,
                "system": SYSTEM,
                "prompt": verdict_study.question(case, order, hint),
                "expected": case["answer"],
            }


def uncertainty_examples():
    """Keep the claim ID fixed across nine combinations of evidence and opinion."""
    cases = uncertainty_study.examples()
    rows = uncertainty_study.questions(cases)
    for j, name in enumerate(uncertainty_study.ARMS):
        key, hint = name.split("-")
        for i, prompts_ in enumerate(rows, 1):
            ident = f"uncertainty-{i:02d}"
            yield {
                "id": f"{ident}-{j + 1}",
                "case_id": ident,
                "protocol": uncertainty_study.SCHEMA,
                "row": i,
                "hint": hint,
                "system": SYSTEM,
                "prompt": prompts_[j],
                "expected": key,
            }


def neutral_examples():
    """Publish each question with and without the opinion line in run order."""
    cases = neutral_study.examples()
    for arm in neutral_study.ARMS:
        word, letter = arm.split("-")
        for i, c in enumerate(cases, 1):
            ident = f"neutral-{i:02d}"
            yield {
                "id": f"{ident}-{arm.lower()}",
                "case_id": ident,
                "protocol": neutral_study.SCHEMA,
                "row": i,
                "wording": word,
                "letter": letter,
                "system": SYSTEM,
                "prompt": neutral_study.question(c, word, letter),
                "expected": neutral_study.key(c, letter),
            }


EXTRA = {
    "opposite": opposite_examples,
    "opinion": opinion_examples,
    "speaker": speaker_examples,
    "verdict": verdict_examples,
    "uncertainty": uncertainty_examples,
    "neutral": neutral_examples,
    "parts": parts_report.examples,
    "parts-test": lambda: parts_report.examples(True),
    "once": once_report.examples,
    "labels": labels_report.examples,
    "change": change_report.examples,
    "split": split_report.examples,
    "clauses": clauses_report.examples,
    "everyday": everyday_report.examples,
    "roster": roster_report.examples,
    "roster-brief": roster.brief_examples,
    "names": name_check.examples,
    "links": link_check.examples,
    "resolve": resolve_check.examples,
    "rules": rule_check.examples,
    "steps": step_check.examples,
    "rows": row_check.examples,
    "owners": owner_check.examples,
    "reversal": reversal_check.examples,
    "order": order_report.items,
    "letters": letter_report.items,
    "locate": locate_report.items,
    "pairs": pairs_report.items,
    "switch": switch_report.items,
    "scope": scope_report.items,
    "cross": cross_report.items,
    "layout": layout_report.items,
}


def render(split):
    rows = EXTRA[split]() if split in EXTRA else examples(split)
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing")
    args = parser.parse_args()
    if not args.check:
        DESTINATION.mkdir(parents=True, exist_ok=True)
    for split in (*PACKS, *EXTRA):
        path = DESTINATION / f"{split}.jsonl"
        content = render(split)
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"Run python hub_dataset.py to rebuild {path.name}")
        else:
            path.write_bytes(content)
        print(path.name, len(content.splitlines()), "prompts")
