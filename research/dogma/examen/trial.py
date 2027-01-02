# SPDX-License-Identifier: AGPL-3.0-or-later
"""Examen · try 40 changes of fact on a local model. No packages required."""

import argparse
import http.client
import json
import sys
import urllib.parse
import zipfile
from pathlib import Path

import audit_exam
import check_exam
import check_replication
import collect_exam as job
import examen as ex
import score_exam as score
from examen import check

LOCAL = (
    "__main__.py",
    "examen.py",
    "collect_exam.py",
    "check_exam.py",
    "audit_exam.py",
    "score_exam.py",
    "trial.py",
    "reader.py",
    "test_exam.py",
    "README.md",
    "PLAN.md",
    "FOLLOWUP.md",
    "balance.py",
    "balance.json",
    "balances.jsonl",
    "REPLICATION.md",
    "replicate.py",
    "replicate.json",
    "check_replication.py",
    "replication.jsonl",
    "replication-scores.json",
    "NOTICE.md",
    "QUICKSTART.md",
    "questions.jsonl",
    "inputs.json",
    "pins.json",
    "results.jsonl",
    "controls.jsonl",
    "scores.json",
    "evidence.json",
    "index.html.in",
)
URL = "http://127.0.0.1:8080/v1"


def asset(name):
    if not zipfile.is_zipfile(sys.argv[0]) and not (ex.HERE / name).exists():
        if name == "style.css":
            return (ex.HERE.parent / name).read_bytes()
        if name == "COPYING":
            return (ex.HERE.parents[2] / "LICENSE").read_bytes()
    return job.source(name)


def verify():
    receipt = json.loads(ex.read("manifest.json"))
    check(
        set(receipt) == {*LOCAL, *job.SHARED, "index.html", "COPYING", "style.css"},
        "Incomplete kit",
    )
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*receipt, "manifest.json"]),
                "Unexpected ZIP member",
            )
    for f, h in receipt.items():
        check(ex.sha(asset(f)) == h, "Changed " + f)
    return {**check_exam.verify(), "replication": check_replication.verify()}


def local(url):
    address = urllib.parse.urlsplit(url)
    check(
        address.scheme == "http"
        and address.hostname in ("127.0.0.1", "localhost", "::1")
        and address.path.rstrip("/") in ("", "/v1")
        and address.username is None
        and not address.query
        and not address.fragment
        and address.port != 0,
        "Expected a local HTTP server",
    )
    return address.hostname, address.port or 80


def request(address, model, prompt, *, limit=ex.LIMIT):
    c = http.client.HTTPConnection(*address, timeout=180)
    try:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": limit,
            "stream": False,
        }
        c.request(
            "POST",
            "/v1/chat/completions",
            ex.compact(payload).encode(),
            {"Content-Type": "application/json"},
        )
        response = c.getresponse()
        check(response.status == 200, "HTTP " + str(response.status))
        choice = json.loads(response.read(1048576))["choices"][0]
        result = {
            "text": choice["message"]["content"],
            "finish": choice["finish_reason"],
        }
        ex.digit(result)
        return result
    finally:
        c.close()


def run(args):
    addr = local(args.url)
    qs = ex.panel(args.seed)
    meta = {"seed": args.seed, "model": args.model, "url": args.url}
    dest = args.out
    rows = []
    if args.resume:
        raw = dest.read_bytes()
        check(not raw or raw.endswith(b"\n"), "Incomplete final line")
        rows = ex.lines(raw)
        check(len(rows) <= len(qs), "Too many saved replies")
        for r, q in zip(rows, qs[: len(rows)], strict=True):
            check(
                all(r[k] == v for k, v in meta.items())
                and r["id"] == q["id"]
                and r["prompt_sha"] == q["prompt_sha"],
                "Changed model, seed, server or prompt",
            )
            ex.digit(r)
    with dest.open("ab" if args.resume else "xb") as f:
        for q in qs[len(rows) :]:
            reply = request(addr, args.model, q["prompt"])
            row = {**meta, "id": q["id"], "prompt_sha": q["prompt_sha"], **reply}
            f.write(ex.encode([row]))
            f.flush()
            rows.append(row)
            if len(rows) % 10 == 0:
                print(len(rows), "of", len(qs), file=sys.stderr, flush=True)
    return rows


def sample(arm):
    return [
        {
            "id": x["id"],
            "prompt_sha": x["prompt_sha"],
            "seed": ex.SEED,
            "model": arm,
            "text": x[arm]["text"],
            "finish": x[arm]["finish"],
        }
        for x in ex.lines(ex.read("results.jsonl"))
    ]


def evaluate(qs, rows, seed):
    grades = ex.grade(qs, rows)
    for k in ("seed", "model", "url"):
        check(len({r.get(k) for r in rows}) == 1, "Mixed " + k)
    check(rows[0].get("seed", seed) == seed, "Wrong seed")
    by_id = {r["id"]: r for r in rows}
    return [
        {**g, "text": by_id[g["id"]]["text"], "finish": by_id[g["id"]]["finish"]}
        for g in grades
    ]


def show_report(result, against):
    for task, v in result.items():
        print(
            f"{task:8} {v['correct']:2}/{v['size']} correct · {v['both']}/{v['size'] // 2} pairs · {v['invalid']} invalid · {v['stuck']} repeated"
        )
    if against:
        for field in ("gains", "losses", "pair_gains", "pair_losses"):
            entries = result["all"][field]
            print(
                len(entries), field.replace("_", " "), "·", ", ".join(entries) or "none"
            )


def score_files(rows, seed=None, against=None, html=None):
    if seed is None:
        seed = rows[0].get("seed", ex.SEED) if rows else ex.SEED
    qs = ex.panel(seed)
    audit_exam.audit(qs)
    items = evaluate(qs, rows, seed)
    before = evaluate(qs, ex.lines(against.read_bytes()), seed) if against else None
    result = score.summarize(qs, items, before)
    show_report(result, against)
    if html:
        import reader

        runs = {"Reference": before, "Trial": items} if before else {"Trial": items}
        page = reader.page(qs, runs, seed)
        with html.open("xb") as out:
            out.write(page)
    return result


def main():
    cli = argparse.ArgumentParser(prog="examen", description=__doc__)
    sub = cli.add_subparsers(dest="action")
    prompts = sub.add_parser("prompts", help="print 80 prompts without the answer key")
    prompts.add_argument("--seed", type=int, default=ex.SEED)
    example = sub.add_parser("example", help="print a published reply file")
    example.add_argument("arm", choices=ex.ARMS)
    trial = sub.add_parser("run", help="query a local chat server and save each reply")
    trial.add_argument("model")
    trial.add_argument("out", type=Path)
    trial.add_argument("--url", default=URL)
    trial.add_argument("--resume", action="store_true")
    trial.add_argument("--seed", type=int, default=ex.SEED)
    grade = sub.add_parser("score", help="check your own replies")
    grade.add_argument("file", type=Path)
    grade.add_argument("--seed", type=int)
    for opt in (trial, grade):
        opt.add_argument("--against", type=Path)
        opt.add_argument("--html", type=Path)
    a = cli.parse_args()
    try:
        if a.action == "prompts":
            qs = ex.panel(a.seed)
            audit_exam.audit(qs)
            sys.stdout.buffer.write(ex.encode(ex.public(q) for q in qs))
        elif a.action == "example":
            verify()
            sys.stdout.buffer.write(ex.encode(sample(a.arm)))
        elif a.action in ("score", "run"):
            if a.html:
                check(not a.html.exists(), "Choose a new report file")
            if a.action == "run":
                check(bool(a.model.strip()), "Provide a model name")
                if a.html:
                    check(
                        a.out.resolve() != a.html.resolve(),
                        "Use separate reply and report files",
                    )
                if a.against:
                    check(
                        a.against.resolve() != a.out.resolve(),
                        "Choose a different reference run",
                    )
                    evaluate(ex.panel(a.seed), ex.lines(a.against.read_bytes()), a.seed)
            rows = run(a) if a.action == "run" else ex.lines(a.file.read_bytes())
            score_files(rows, a.seed, a.against, a.html)
        else:
            report = verify()
            print("Examen · Qwen3.8 27B · 40 pairs · seed", ex.SEED)
            for name, r in report["runs"].items():
                v = r["all"]
                print(
                    f"{name:10} {v['correct']}/80 correct · {v['both']}/40 pairs · {len(v['gains'])} gained · {len(v['losses'])} lost"
                )
            print(f"{report['matched']}/80 switch-off controls matched exactly.")
            extra = report["balance_followup"]
            print(
                f"Balance follow-up · {extra['matched']}/20 matched · {extra['units']}/20 final digits correct"
            )
            fresh = report["replication"]
            print(
                f"New transactions · {fresh['baseline']}/20 direct · {fresh['units']}/20 final digits from full balances · {fresh['exact']}/20 exact totals"
            )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        http.client.HTTPException,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(1, f"Could not run Examen. {exc}\n")


if __name__ == "__main__":
    main()
