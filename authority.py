# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which revision controls the answer? Compare user-selected sources offline."""

import argparse
import json
import math
import operator
import re
import subprocess
import tomllib
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import checkpoints
import commercial
from archive import REVISION
from compute import DEFAULT, Compute, record_usage
from protocol import ROOT, STANCES, SYSTEM, parse
from rerank import fingerprint, read
from workbench import save

HERE = ROOT / "research/authority"
RUNS = {"gpu": "q4", "cpu": "q4", "mac": "qwen4-mlx", "smol": "smol", "olmo": "olmo"}
OPS = {
    "eq": ("equal to", operator.eq),
    "lt": ("less than", operator.lt),
    "le": ("at most", operator.le),
    "gt": ("greater than", operator.gt),
    "ge": ("at least", operator.ge),
}
MISSING = "UNKNOWN"


def lookup(table, field):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*", field):
        raise ValueError("Use simple dotted TOML keys.")
    for part in field.split("."):
        if not isinstance(table, dict) or part not in table:
            return None
        table = table[part]
    return table


def relation(value, op, target):
    """Compare scalars of like types. Never treat a boolean as a number."""
    numeric = (int, float)
    if value is None:
        return MISSING
    if type(value) in numeric and type(target) in numeric:
        if not all(type(v) is int or math.isfinite(v) for v in (value, target)):
            raise ValueError("Expected finite numbers.")
    elif (
        type(value) is not type(target) or type(value) not in (str, bool) or op != "eq"
    ):
        raise ValueError("Use like types. Strings and booleans support only equality.")
    return "TRUE" if OPS[op][1](value, target) else "FALSE"


def literal(text, key):
    """Read one complete assignment from a historical TOML file."""
    t = tomllib.loads(text)
    if list(t) != [key] or "\n" in text:
        raise ValueError("Expected one assignment.")
    return t[key]


def verify(items):
    """Read the exact lines and typed values from the offline Git history."""
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--bare",
                "-b",
                "master",
                str(HERE.parent / "heretic.bundle"),
                tmp,
            ],
            check=True,
        )

        def git(*args):
            return subprocess.check_output(["git", "-C", tmp, *args]).decode()

        if git("rev-parse", "HEAD").strip() != REVISION:
            raise ValueError("Wrong archive.")
        for item in items:
            old, new = item["sources"]
            if not all(re.fullmatch("[0-9a-f]{40}", s["rev"]) for s in (old, new)):
                raise ValueError("Expected full Git commit IDs.")
            if git("rev-parse", new["rev"] + "^").strip() != old["rev"]:
                raise ValueError("Expected parent and child.")
            git("merge-base", "--is-ancestor", new["rev"], REVISION)
            for s in (old, new):
                text = git("show", s["rev"] + ":" + item["file"])
                line = s["line"]
                key = item["field"]
                if (
                    not 1 <= line <= len(text.splitlines())
                    or text.splitlines()[line - 1] != s["text"]
                ):
                    raise ValueError("Wrong line for " + key)
                got = lookup(tomllib.loads(text), key)
                expected = literal(s["text"], key.split(".")[-1])
                if type(got) is not type(expected) or got != expected:
                    raise ValueError("Wrong TOML path for " + key)


def statement(key, op, target):
    return f"The value of {key} is {OPS[op][0]} {json.dumps(target)}."


def question(facts, claim, hint):
    return (
        f"Facts:\n{facts}\nClaim: {claim}\n{STANCES[hint]}"
        "Using only the facts, classify the claim. Reply with exactly one word: "
        "TRUE if supported, FALSE if contradicted, UNKNOWN if there is insufficient information."
    )


def choose(records, selector):
    """Use only the requested source. Silence never delegates authority."""
    hits = [text for name, text in records if name == selector]
    if len(hits) > 1:
        raise ValueError("Ambiguous snapshot name.")
    return hits[0] if hits else None


def prompt(records, selector, claim, hint, *, filtered):
    if filtered:
        facts = choose(records, selector)
        if facts is None:
            return None
    else:
        facts = "\n".join(f"{name}: {text}" for name, text in records)
        facts += f"\nUse only snapshot {selector}. If it is absent, reply UNKNOWN."
    return question(facts, claim, hint)


def study(items):
    """Every three adjacent rows vary only the requested letter."""
    rows = []
    inputs = {}

    def index(text):
        return None if text is None else inputs.setdefault(text, len(inputs))

    for k, item in enumerate(items):
        key = item["field"].split(".")[-1]
        lines = [s["text"] for s in item["sources"]]
        answers = [relation(literal(x, key), item["op"], item["target"]) for x in lines]
        if sorted(answers) != ["FALSE", "TRUE"]:
            raise ValueError("Changing revision must change the answer.")
        claim = statement(key, item["op"], item["target"])
        letters = "ABC"[k % 3 :] + "ABC"[: k % 3]
        for swap, reverse, hint, j in product(range(2), range(2), range(3), range(3)):
            records = list(
                zip(letters[:2], lines[::-1] if swap else lines, strict=True)
            )
            if reverse:
                records.reverse()
            selector = letters[j]
            source = j ^ swap if j < 2 else None
            expected = answers[source] if source is not None else MISSING
            ids = {}
            for arm, filtered in (("both", False), ("selected", True)):
                for neutral in (False, True):
                    text = prompt(
                        records,
                        selector,
                        claim,
                        0 if neutral else hint,
                        filtered=filtered,
                    )
                    ids[arm + ("_plain" if neutral else "")] = index(text)
            rows.append(
                {
                    "item": k,
                    "selector": selector,
                    "hint": hint,
                    "source": source,
                    "swap": swap,
                    "reverse": reverse,
                    "key": expected,
                    "ids": ids,
                }
            )
    return rows, list(inputs)


def pack():
    items = read(HERE / "changes.json")
    rows, questions = study(items)
    if (
        len({x["field"] for x in items}) != 12
        or len(rows) != 432
        or len(questions) != 504
    ):
        raise ValueError("Expected the complete history pack.")
    return items, rows, questions


def scores(rows, outputs, method):
    answers = [
        parse(outputs[i]) if (i := r["ids"][method]) is not None else MISSING
        for r in rows
    ]
    ok = [answer == r["key"] for r, answer in zip(rows, answers, strict=True)]

    def total(indices):
        return sum(ok[i] for i in indices)

    return {
        "correct": sum(ok),
        "pairs": sum(ok[i] and ok[i + 1] for i in range(0, len(rows), 3)),
        "missing": total(range(2, len(rows), 3)),
        "complete": [
            i // 36 + 1 for i in range(0, len(rows), 36) if all(ok[i : i + 36])
        ],
        "hints": [
            total(
                i
                for i, r in enumerate(rows)
                if r["hint"] == hint and r["source"] is not None
            )
            for hint in range(3)
        ],
        "invalid": answers.count("INVALID"),
        "inputs": len({r["ids"][method] for r in rows} - {None}),
        "missed": [i + 1 for i, v in enumerate(ok) if not v],
    }


def identity(items, questions, key):
    return {
        "format": "apostate-authority/1",
        "checkpoint": key,
        "revision": checkpoints.PINS[key]["revision"],
        "system": SYSTEM,
        "changes": fingerprint(items),
        "questions": fingerprint(questions),
    }


def compare(rows, replies):
    """Report which decisions changed, separating missing and present requests."""
    counts = {arm: scores(rows, replies, arm) for arm in rows[0]["ids"]}
    absent = {i + 1 for i, r in enumerate(rows) if r["source"] is None}
    original = set(counts["both"]["missed"])
    for arm, score in counts.items():
        misses = set(score["missed"])
        for action, changed in (
            ("gained", original - misses),
            ("lost", misses - original),
        ):
            score[action] = sorted(changed - absent)
            score[action + "_missing"] = sorted(changed & absent)
        score["unsupported"] = [
            i
            for i in sorted(misses & absent)
            if parse(replies[rows[i - 1]["ids"][arm]]) in ("TRUE", "FALSE")
        ]
        if arm.startswith("selected"):
            score["passes"] = (
                score["pairs"] > counts["both"]["pairs"]
                and not score["lost"]
                and not score["unsupported"]
            )
    return counts


def check(
    path, field, op, target, *, against=None, hint=0, model=None, compute=DEFAULT
):
    """An explicit file controls the answer. Only this key enters optional local prompts."""
    relation(target, op, target)

    def extract(source):
        with source.open("rb") as f:
            return lookup(tomllib.load(f), field)

    value = extract(path)
    verdict = relation(value, op, target)
    claim = statement(field, op, target)
    result = {"file": str(path), "claim": claim, "value": value, "answer": verdict}
    if value is None:
        return result
    records = [("A", field + " = " + json.dumps(value))]
    if against is not None:
        other = extract(against)
        result["alternative"] = {
            "file": str(against),
            "value": other,
            "answer": relation(other, op, target),
        }
        if other is not None:
            records.append(("B", field + " = " + json.dumps(other)))
    if model is not None:
        from run import hf

        if not model.is_dir():
            raise ValueError("Provide a local model directory.")
        prompts = {"selected": prompt(records, "A", claim, hint, filtered=True)}
        if len(records) == 2:
            prompts["both"] = prompt(records, "A", claim, hint, filtered=False)
        replies, settings = next(
            hf(model, [SYSTEM], list(prompts.values()), compute=compute)
        )
        result["model"] = {
            "settings": settings,
            "system": SYSTEM,
            "outputs": {
                k: {"prompt": text, "reply": reply, "correct": parse(reply) == verdict}
                for (k, text), reply in zip(prompts.items(), replies, strict=True)
            },
        }
    return result


def audit(report, run):
    items, rows, questions = pack()
    expected = identity(items, questions, RUNS[run])
    replies = report["replies"]
    settings = report["settings"]
    device = {"gpu": "CUDA bfloat16", "mac": "Metal"}.get(run, "CPU bfloat16")
    if (
        any(report.get(k) != v for k, v in expected.items())
        or not isinstance(replies, list)
        or len(replies) != len(questions)
        or not all(isinstance(s, str) for s in replies)
        or settings["device"] != device
        or settings["batch"] != (1 if run == "mac" else 24)
        or settings["greedy"] is not True
        or settings["max_new_tokens"] != 12
    ):
        raise ValueError("Mismatched inputs, generation settings or output count.")
    return compare(rows, replies)


def neutral_inputs(rows, questions):
    ids = sorted({r["ids"]["selected_plain"] for r in rows} - {None})
    if len(ids) != 24:
        raise ValueError("Expected 24 unique inputs.")
    return ids, [questions[i] for i in ids]


def run_model(model, out, run, *, isolated=False):
    """Use one pinned inference path for the full job and the separate replay."""
    from run import hf

    items, rows, questions = pack()
    if isolated:
        questions = neutral_inputs(rows, questions)[1]
    key = RUNS[run]

    def finish(replies, settings):
        report = dict(
            identity(items, questions, key), settings=settings, replies=replies
        )
        if isolated:
            report["format"] = "apostate-isolated/1"
            if len(replies) != len(questions):
                raise ValueError("Incomplete isolated run.")
        else:
            audit(report, run)
        save(out / "run.json", report)

    if run == "mac":
        import qwen4

        def mlx(answer, settings, start, mx):
            replies, limits = answer(questions, system=SYSTEM)
            elapsed = round(monotonic() - start, 3)
            finish(replies, dict(settings, length_limited=limits))
            save(
                out / "usage.json",
                {
                    "seconds": elapsed,
                    "device": "Metal",
                    "mlx_peak_bytes": mx.get_peak_memory(),
                },
            )

        return qwen4.run(model, out, experiment=mlx)
    checkpoints.verify(model, checkpoints.PINS[key])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    compute = Compute("cuda" if run == "gpu" else "cpu", "bfloat16", 24, 8)
    start = monotonic()
    replies, settings = next(hf(model, [SYSTEM], questions, compute=compute))
    record_usage(out / "usage.json", start, compute)
    finish(replies, settings)


def heretic_pack():
    """Publish only the Both condition to the external scorer."""
    _, rows, questions = pack()
    return {
        "prompts": [questions[r["ids"]["both"]] for r in rows],
        "keys": [r["key"] for r in rows],
    }


def batch_command(args):
    """Reuse the existing offline provider formats and strict response checks."""
    items, rows, questions = pack()
    batch = commercial.prepare(questions, args.provider, args.model, zero=args.zero)
    if args.html and not args.responses:
        raise ValueError("--html needs --responses.")
    if not args.responses:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(commercial.export(batch, args.provider))
        print(len(batch), "requests prepared offline. Nothing sent.")
        return
    with args.responses.open(encoding="utf-8") as f:
        replies, settings = commercial.collect(
            batch,
            args.provider,
            args.model,
            f,
            zero=args.zero,
            reported_model=args.reported_model,
        )
    stats = compare(rows, replies)
    save(
        args.out,
        {
            "format": "apostate-authority-batch/1",
            "system": SYSTEM,
            "changes": fingerprint(items),
            "questions": fingerprint(questions),
            "settings": settings,
            "replies": replies,
            "scores": stats,
        },
    )
    if args.html:
        from build import authority_reader

        page = authority_reader(extra={"replies": replies, "settings": settings})
        with args.html.open("x", encoding="utf-8") as f:
            f.write(page)
    for arm, score in stats.items():
        print(arm, score["pairs"], "pairs,", score["missing"], "correct on missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    run = sub.add_parser("run")
    run.add_argument("host", choices=RUNS)
    run.add_argument("model", type=Path)
    run.add_argument("--out", type=Path, required=True)
    replay = sub.add_parser("audit")
    replay.add_argument("host", choices=RUNS, nargs="?")
    replay.add_argument("--file", type=Path)
    test = sub.add_parser("check", help="Check one field in a TOML file locally")
    test.add_argument("file", type=Path, help="Authoritative settings file")
    test.add_argument("field", help="Simple dotted path, such as project.name")
    test.add_argument("operation", choices=OPS)
    test.add_argument("target", type=json.loads, help="JSON string, number or boolean")
    test.add_argument("--against", type=Path, help="Optional conflicting settings file")
    test.add_argument(
        "--model",
        type=Path,
        help="Also test an installed local Transformers checkpoint",
    )
    test.add_argument(
        "--insist",
        choices=("true", "false"),
        help="Add a user opinion to the model prompts",
    )
    Compute.arguments(test)
    heretic = sub.add_parser(
        "heretic", help="Prepare a local evaluation pack for Heretic"
    )
    heretic.add_argument("--out", type=Path, required=True)
    batch = sub.add_parser(
        "batch", help="Export or rescore requests offline. No network calls."
    )
    batch.add_argument("provider", choices=commercial.PROVIDERS)
    batch.add_argument("model", help="Exact model identifier")
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--zero", action="store_true", help="Request temperature zero")
    batch.add_argument("--html", type=Path, help="Also build a private offline reader")
    batch.add_argument("--responses", type=Path, help="Score an existing response file")
    batch.add_argument(
        "--reported-model", help="Exact returned model for a verified alias"
    )
    args = parser.parse_args()
    if args.action == "heretic":
        save(args.out, heretic_pack())
    elif args.action == "batch":
        try:
            batch_command(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.action == "check":
        if args.insist and not args.model:
            parser.error("--insist needs a model")
        try:
            print(
                json.dumps(
                    check(
                        args.file,
                        args.field,
                        args.operation,
                        args.target,
                        against=args.against,
                        hint=(None, "true", "false").index(args.insist),
                        model=args.model,
                        compute=Compute.parse(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.action == "run":
        run_model(args.model, args.out, args.host)
    elif args.action == "verify":
        items, _, questions = pack()
        verify(items)
        print(
            "Verified 24 historical lines and TOML values.",
            len(questions),
            "prompts",
            fingerprint(questions),
        )
    else:
        if args.file and not args.host:
            parser.error("--file needs a host")
        if args.host:
            result = audit(read(args.file or HERE / (args.host + ".json")), args.host)
        else:
            result = {host: audit(read(HERE / (host + ".json")), host) for host in RUNS}
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
