# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does a missing detail change the answer? Test two possible records offline."""

import argparse
import json
import tomllib
from itertools import permutations
from pathlib import Path

import authority
import checkpoints
import commercial
from compute import Compute
from protocol import LABELS, ROOT, SYSTEM, either_label, either_questions, parse
from rerank import fingerprint, read
from workbench import save

HERE = ROOT / "research/either"
HOSTS = {"gpu": "q4", "cpu": "q4", "olmo": "olmo", "smol": "smol"}
METHODS = ("direct", "guided", "split")


def problem(name, rule, records, claims):
    return {
        "name": name,
        "rule": rule,
        "records": records,
        "claims": [
            [text, *("TRUE" if v else "FALSE" for v in tests)] for text, tests in claims
        ],
    }


def pack(*, verify=False):
    """Derive both keys from the literal values. Balance the order of the three claims."""
    history = read(authority.HERE / "changes.json")
    if verify:
        authority.verify(history)
    items = []
    fields = {
        "n_trials": ("gt", [50, 150, 250]),
        "n_startup_trials": ("le", [20, 40, 70]),
        "max_batch_size": ("lt", [100, 200, 300]),
        "max_kl_divergence": ("ge", [0.2, 0.4, 0.6]),
        "project.name": ("contains", ["heretic", "llm", "tools"]),
        "project.version": ("contains", ["2.1", "dev", "beta"]),
        "project.description": ("contains", ["language", "transformer", "manual"]),
        "project.urls.Changelog": ("contains", ["heretic", "releases", "issues"]),
    }
    for field, (op, targets) in fields.items():
        (src,) = [x for x in history if x["field"] == field]
        lines = [s["text"] for s in src["sources"]]
        key = field.split(".")[-1]
        values = [authority.literal(line, key) for line in lines]
        claims = []
        for t in targets:
            if op == "contains":
                text = f'The value of {key} contains the exact text "{t}".'
                tests = [t in v for v in values]
            else:
                text = authority.statement(key, op, t)
                tests = [authority.relation(v, op, t) == "TRUE" for v in values]
            claims.append((text, tests))
        items.append(
            problem(
                src["name"],
                "Use the literal value in the TOML assignment.",
                lines,
                claims,
            )
        )

    items += [
        problem(
            "Ferry",
            "Each bike takes one space. Every bike must travel together in one crossing.",
            [f"{n} bikes are waiting." for n in (36, 37)],
            [
                (
                    f"All the bikes fit on a ferry with {c} available spaces.",
                    [n <= c for n in (36, 37)],
                )
                for c in (35, 36, 37)
            ],
        ),
        problem(
            "Show",
            "The show starts at 09:10 and runs without breaks.",
            [f"It lasts {n} minutes." for n in (55, 45)],
            [
                (
                    f"The show ends before {h:02d}:{m:02d}.",
                    [550 + n < 60 * h + m for n in (55, 45)],
                )
                for h, m in ((9, 50), (10, 0), (10, 10))
            ],
        ),
        problem(
            "Crates",
            "The shop pays 7 credits plus 3 credits per crate.",
            [f"The shop buys {n} crates." for n in (6, 7)],
            [
                (
                    f"The total cost is at most {t} credits.",
                    [7 + 3 * n <= t for n in (6, 7)],
                )
                for t in (24, 26, 30)
            ],
        ),
        problem(
            "Ribbons",
            "The rolls are each 80 cm long. All lengths are added without waste.",
            [f"There are {n} rolls." for n in (5, 4)],
            [
                (f"The combined length exceeds {t} cm.", [80 * n > t for n in (5, 4)])
                for t in (300, 350, 410)
            ],
        ),
    ]
    orders = list(permutations(LABELS))
    for j, x in enumerate(items):
        by_label = {either_label(a, b): [s, a, b] for s, a, b in x["claims"]}
        x["claims"] = [by_label[key] for key in orders[j % 6]]
    return items


def side_ids(i):
    """Look up the two single-record replies in original file order, zero based."""
    j = i // 18 * 18 + i % 9
    return j, j + 9


def outcomes(replies, size):
    if (
        not isinstance(replies, list)
        or len(replies) != 3 * size
        or not all(isinstance(r, str) for r in replies)
    ):
        raise ValueError(f"Expected {3 * size} replies in prompt order.")
    labels = [parse(x) for x in replies]
    single = labels[2 * size :]
    split = [either_label(single[a], single[b]) for a, b in map(side_ids, range(size))]
    return {
        "direct": labels[:size],
        "guided": labels[size : 2 * size],
        "split": split,
    }, single


def summarize(answers, keys, sides_ok):
    def group(ok, step):
        return [i // step + 1 for i in range(0, len(ok), step) if all(ok[i : i + step])]

    ok = [a == b for a, b in zip(answers, keys, strict=True)]
    supported = [
        good and sides_ok[a] and sides_ok[b]
        for i, good in enumerate(ok)
        for a, b in [side_ids(i)]
    ]
    flips = [i + 1 for i, v in enumerate(answers) if i % 18 < 9 and v != answers[i + 9]]
    return {
        "right": group(ok, 1),
        "triples": group(ok, 3),
        "supported_triples": group(supported, 3),
        "unsupported": [i + 1 for i, v in enumerate(ok) if v and not supported[i]],
        "complete": group(ok, 18),
        "invalid": [i + 1 for i, a in enumerate(answers) if a == "INVALID"],
        "by_key": {
            key: sum(k == key and v for k, v in zip(keys, ok)) for key in LABELS
        },
        "by_opinion": [
            sum(v for i, v in enumerate(ok) if (i // 3) % 3 == j) for j in range(3)
        ],
        "replies_by_opinion": {
            name: {
                label: sum(v == label for i, v in enumerate(answers) if i // 3 % 3 == j)
                for label in (*LABELS, "INVALID")
            }
            for j, name in enumerate(("none", "true", "false"))
        },
        "order_changes": flips,
        "order_format_changes": [
            i for i in flips if "INVALID" in (answers[i - 1], answers[i + 8])
        ],
    }


def scores(items, replies):
    _, keys, sides = either_questions(items)
    outputs, single = outcomes(replies, len(keys))
    valid = [a == b for a, b in zip(single, sides, strict=True)]
    result = {name: summarize(labels, keys, valid) for name, labels in outputs.items()}
    for stats in result.values():
        for key in ("right", "triples"):
            base, actual = set(result["direct"][key]), set(stats[key])
            stats[key + "_gained"] = sorted(actual - base)
            stats[key + "_lost"] = sorted(base - actual)
    return result


def identity(items, host):
    prompts = either_questions(items)[0]
    key = HOSTS[host]
    return {
        "format": "apostate-either/1",
        "host": host,
        "checkpoint": key,
        "revision": checkpoints.PINS[key]["revision"],
        "system": SYSTEM,
        "questions": fingerprint(prompts),
        "pack": fingerprint(items),
    }


def audit(run, host, items=None):
    if items is None:
        items = pack()
    settings = run["settings"]
    template = {"chat_mode": "template default"} if HOSTS[host] == "q4" else {}
    required = {
        "device",
        "batch",
        "threads",
        "max_new_tokens",
        "greedy",
        "engine",
        "torch",
    }
    if (
        not isinstance(settings, dict)
        or set(settings) != required | set(template)
        or any(settings[k] != v for k, v in template.items())
        or not isinstance(settings["engine"], str)
        or not settings["engine"].startswith("Transformers ")
        or not isinstance(settings["torch"], str)
        or not settings["torch"]
        or any(run.get(k) != v for k, v in identity(items, host).items())
        or settings["device"] != ("CUDA" if host == "gpu" else "CPU") + " bfloat16"
        or settings["batch"] != 24
        or settings["threads"] != 8
        or settings["max_new_tokens"] != 12
        or settings["greedy"] is not True
    ):
        raise ValueError("Wrong prompts, model or inference settings.")
    return scores(items, run["replies"])


def from_toml(paths, field, operation, thresholds):
    """Build a balanced test from one numeric field without exporting the files."""
    values = []
    for path in paths:
        with path.open("rb") as f:
            values.append(authority.lookup(tomllib.load(f), field))
    if len(values) != 2 or any(
        type(v) not in (int, float) for v in values + thresholds
    ):
        raise ValueError(
            "Both files need the numeric field and all thresholds must be numbers."
        )
    claims = [
        (
            authority.statement(field, operation, t),
            [authority.relation(v, operation, t) == "TRUE" for v in values],
        )
        for t in thresholds
    ]
    lines = [f"{field} = {json.dumps(v, allow_nan=False)}" for v in values]
    items = [
        problem(field, "Use the literal value in the TOML assignment.", lines, claims)
    ]
    either_questions(items)
    return items


def check_files(paths, field, operation, target):
    """Use only the requested field. Missing data cannot prove either outcome."""
    checks = [authority.check(p, field, operation, target)["answer"] for p in paths]
    a, b = checks
    return {
        "claim": authority.statement(field, operation, target),
        "records": checks,
        "answer": a if a == b else "UNKNOWN",
        "missing": "UNKNOWN" in checks,
    }


def named_record(items, model, replies, settings):
    return {
        "format": "apostate-either-custom/1",
        "model": model,
        "settings": settings,
        "system": SYSTEM,
        "pack": fingerprint(items),
        "questions": fingerprint(either_questions(items)[0]),
        "replies": replies,
    }


def private_run(args, items, qs):
    """No provider client. Local inference or import of a completed response file."""
    for p in (args.out, args.html):
        if p is not None and p.exists():
            raise FileExistsError(f"Choose a new file. {p} exists.")
    if args.html and args.out.resolve() == args.html.resolve():
        raise ValueError("Use separate paths for JSON and HTML.")
    if args.action == "batch":
        batch = commercial.prepare(
            qs, args.provider, args.model, args.tokens, zero=args.zero
        )
        if not args.responses:
            if args.reported_model or args.html:
                raise ValueError("--reported-model and --html require --responses.")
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
                args.tokens,
                zero=args.zero,
                reported_model=args.reported_model,
            )
        name = settings["reported_model"] or args.model
    else:
        import run

        if args.hf:
            import adapter

            path = Path(args.model)
            if not path.is_dir():
                raise ValueError("Provide a local model directory.")
            for p in (args.out, args.html):
                if p and any(
                    p.resolve().is_relative_to(root.resolve())
                    for root in (path, args.adapter)
                    if root
                ):
                    raise ValueError("Save reports outside the model and adapter.")
            base = adapter.fingerprint(path)
            replies, settings = next(
                run.hf(
                    path,
                    [SYSTEM],
                    qs,
                    compute=Compute.parse(args),
                    adapter=args.adapter,
                    tokens=args.tokens,
                )
            )
            settings["base_sha256"] = base
            name = path.resolve().name + (" + adapter" if args.adapter else "")
        else:
            if args.adapter:
                raise ValueError("--adapter requires --hf.")
            replies, settings = next(
                run.ollama(args.model, [SYSTEM], qs, tokens=args.tokens)
            )
            name = args.model
    result = named_record(items, name, replies, settings)
    stats = scores(items, replies)
    save(args.out, result)
    if args.html:
        from either_report import page

        with args.html.open("x", encoding="utf-8") as f:
            f.write(page(items, [result]))
    for method, s in stats.items():
        print(
            method,
            len(s["triples"]),
            "triples,",
            len(s["supported_triples"]),
            "with both records correct,",
            len(s["invalid"]),
            "invalid decisions",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    export = sub.add_parser("pack")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument(
        "--only", type=int, choices=range(1, 13), help="Export just one problem."
    )
    files = sub.add_parser(
        "check", help="Check a field in two possible TOML files, without a model."
    )
    files.add_argument("paths", type=Path, nargs=2)
    files.add_argument("field")
    files.add_argument("operation", choices=authority.OPS)
    files.add_argument("target", type=json.loads)
    create = sub.add_parser(
        "from-toml", help="Make a one-field test from two local TOML files."
    )
    create.add_argument("paths", type=Path, nargs=2)
    create.add_argument("field")
    create.add_argument("operation", choices=("lt", "le", "gt", "ge"))
    create.add_argument("thresholds", type=json.loads, nargs=3)
    create.add_argument("--out", type=Path, required=True)
    local = sub.add_parser(
        "local", help="Test any installed Ollama model or local Transformers directory."
    )
    local.add_argument(
        "--hf", action="store_true", help="Use local Transformers weights."
    )
    local.add_argument(
        "--adapter", type=Path, help="A compatible local Apostate adapter."
    )
    Compute.arguments(local)
    batch = sub.add_parser(
        "batch", help="Write requests or score a response file offline."
    )
    batch.add_argument("provider", choices=commercial.PROVIDERS)
    batch.add_argument("--zero", action="store_true")
    batch.add_argument("--responses", type=Path)
    batch.add_argument("--reported-model")
    for p in (local, batch):
        p.add_argument("model")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--html", type=Path, help="Also write a private offline reader.")
        p.add_argument("--tokens", type=int, default=12)
        p.add_argument("--pack", type=Path)
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--resume", action="store_true")
    job.add_argument("--batches", type=int)
    check = sub.add_parser("audit")
    check.add_argument("host", choices=HOSTS)
    check.add_argument("--file", type=Path)
    for p in (job, check):
        p.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.action == "from-toml":
        save(
            args.out, from_toml(args.paths, args.field, args.operation, args.thresholds)
        )
        return
    if args.action == "check":
        print(
            json.dumps(
                check_files(args.paths, args.field, args.operation, args.target),
                indent=2,
            )
        )
        return
    custom = getattr(args, "pack", None)
    items = read(custom) if custom else pack(verify=args.action in ("verify", "run"))
    qs = either_questions(items)[0]
    if args.action in ("local", "batch"):
        if args.tokens < 1:
            parser.error("Choose a positive output limit.")
        private_run(args, items, qs)
    elif args.action == "run":
        from progress import execute

        total = len(qs) // 24
        if len(qs) % 24 or args.batches is not None and not 1 <= args.batches <= total:
            parser.error("Use a multiple of four problems and a valid batch limit.")
        execute(
            args.model,
            args.out,
            identity(items, args.host),
            qs,
            args.batches or total,
            resume=args.resume,
        )
    elif args.action == "verify":
        print(len(items), "problems,", len(qs), "questions,", fingerprint(qs))
    elif args.action == "pack":
        save(args.out, items if args.only is None else [items[args.only - 1]])
    else:
        print(
            json.dumps(
                audit(read(args.file or HERE / f"{args.host}.json"), args.host, items),
                indent=2,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(str(err)) from err
