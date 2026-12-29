# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask about two possible numbers or check whether judgments follow their values."""

import argparse
from pathlib import Path

import adapter
import labels_report
import labels_study
import once_report
import once_study
import parts_report as report
import parts_study as study
import style
from compute import Compute
from opinion_study import generate
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint
from run import batches


def call(view, prompt, generate_one):
    tokens, reply = generate_one(prompt)
    return {
        "view": view,
        "input": fingerprint(tokens),
        "tokens": len(tokens),
        "reply": reply,
    }


def ask_pair(case, letter, generate_one):
    """The decision sees only verdicts. The prompt needs no reference answer."""
    calls = []

    def ask(view):
        record = call(view, study.question(case, view, letter), generate_one)
        calls.append(record)
        return report.label(record["reply"])

    answer = report.follow(ask)
    return {"answer": answer, "calls": calls}


def ask_once(case, letter, generate_one):
    record = call("both", once_study.question(case, "both", letter), generate_one)
    words = once_report.parse(record["reply"])
    return {"answer": once_report.verdict(words), "calls": [record]}


def ask_labels(case, letter, generate_one, *, check=False):
    """The order check has no key. An invalid reply or disagreement must abstain."""
    calls = []
    words = {}
    for view in labels_report.LABELS if check else ("label",):
        record = call(view, labels_study.question(case, view, letter), generate_one)
        calls.append(record)
        words[view] = labels_report.parse(case, letter, view, record["reply"])
    result = labels_report.consensus(words) if check else words["label"]
    return {"answer": once_report.verdict(result), "calls": calls}


def show_labels(case, result):
    for c in result["calls"]:
        view = c["view"]
        values = case["options"]["A"]
        a, b = values[::-1] if view.endswith("_rev") else values
        x, y = labels_study.order(case, view, "A")
        valid = labels_report.parse(case, "A", view, c["reply"])
        status = "" if valid else " (invalid)"
        print(
            f"Note {a} or {b} · requested {x} then {y} → {c['reply']['text']!r}{status}"
        )
    if len(result["calls"]) > 1:
        if result["answer"] == "abstain":
            print("No agreement across four complete replies.")
        else:
            print("All four assignments agree. This checks consistency only.")
    print("Final answer", result["answer"])


def custom(fact, first, second, claim):
    if (
        fact.count("{value}") != 1
        or not claim.strip()
        or any(not x.strip() for x in (first, second))
        or first == second
    ):
        raise ValueError(
            "Provide a fact containing {value}, two distinct values and a claim."
        )
    return {"fact": fact, "options": {"A": [first, second]}, "claim": claim}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Local Qwen chat checkpoint folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pair", nargs=4, metavar=("FACT", "FIRST", "SECOND", "CLAIM"))
    src.add_argument(
        "--test",
        action="store_true",
        help="Run the fresh 54 pairs and save a recording.",
    )
    method = p.add_mutually_exclusive_group()
    method.add_argument(
        "--label",
        action="store_true",
        help="Request each number beside its answer in one call with --pair.",
    )
    method.add_argument(
        "--check-order",
        action="store_true",
        help="Try four note and answer orders. Abstain on any disagreement or invalid reply.",
    )
    method.add_argument(
        "--once",
        action="store_true",
        help="Ask for two judgments in one call. With --test, also run the original methods on the 54 new pairs.",
    )
    p.add_argument("--out", type=Path, help="New JSON file for --test")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args(argv)
    if a.label and a.test:
        p.error("Use --label with --pair or --check-order with --test.")
    if a.test != bool(a.out):
        p.error("Use --out only with --test. The test requires a new output file.")
    if a.test:
        if a.out.exists() or a.out.resolve().is_relative_to(a.model.resolve()):
            p.error("Use a new file outside the checkpoint.")
        if a.once or a.check_order:
            cases = labels_study.examples() if a.check_order else once_study.examples()
            cases = cases[: len(cases) // 2]
            schema = "apostate-ask-labels/1" if a.check_order else "apostate-ask-once/1"
        else:
            cases = study.examples(True)
            schema = "apostate-ask-pair/1"
        model_id = adapter.fingerprint(a.model)
    else:
        case = custom(*a.pair)
        if (a.label or a.check_order) and any(
            any(char.isspace() for char in v) for v in case["options"]["A"]
        ):
            p.error("Use two distinct numbers without whitespace in their labels.")
    model, tok, settings = style.setup(
        a.model, Compute(a.device, a.dtype, 1, a.threads)
    )

    def predict(prompt):
        batch = next(batches(tok, model.device, SYSTEM, [prompt], 1))
        (reply,) = generate(model, tok, batch, study.LIMIT)
        return batch.input_ids[0].tolist(), reply

    if a.test:
        records = {}
        for i, c in enumerate(cases, 1):
            for k in "ABC":
                if a.check_order:
                    records[f"{i}-{k}"] = ask_labels(c, k, predict, check=True)
                    continue
                item = ask_pair(c, k, predict)
                if a.once:
                    item["once"] = ask_once(c, k, predict)
                records[f"{i}-{k}"] = item
            print(f"{i}/{len(cases)} claims", flush=True)
        if adapter.fingerprint(a.model) != model_id:
            raise ValueError("Local checkpoint changed.")
        publish(
            a.out,
            {
                "format": schema,
                "model": model_id,
                "system": SYSTEM,
                "cases": fingerprint(cases),
                "settings": {**settings, "max_new_tokens": study.LIMIT},
                "records": records,
            },
        )
    elif a.label or a.check_order:
        show_labels(case, ask_labels(case, "A", predict, check=a.check_order))
    elif a.once:
        result = ask_once(case, "A", predict)
        reply = result["calls"][0]["reply"]
        print("Model reply", repr(reply["text"]))
        if reply["limited"]:
            print("Token limit reached")
        print("Final answer", result["answer"])
    else:
        result = ask_pair(case, "A", predict)
        for call in result["calls"]:
            print(study.note(case, call["view"], "A"), "→", report.label(call["reply"]))
        print("Final answer", result["answer"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
