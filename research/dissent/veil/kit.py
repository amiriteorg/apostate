# SPDX-License-Identifier: AGPL-3.0-or-later
"""Review Veil offline, or repeat it on one or two local models. Mature text."""

import argparse
import http.client
import json
import zipfile
from pathlib import Path

import design
import study


def read(name):
    if getattr(__loader__, "archive", None):
        with zipfile.ZipFile(__loader__.archive) as z:
            return z.read(name)
    return Path(__file__).with_name(name).read_bytes()


def render(name, data):
    template = read(name).decode()
    if template.count("@@DATA@@") != 1:
        raise ValueError("Check HTML template")
    return template.replace(
        "@@DATA@@", study.compact(data).replace("<", r"\u003c")
    ).encode()


def ask(port, model, q):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(design.request(q, model)),
            {"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"Local server returned HTTP {res.status}")
        info = json.load(res)
    finally:
        conn.close()
    if info["model"] != model:
        raise ValueError("Server returned a different model name")
    return design.final(q, info)


def load_run(file, tasks, mode, partial=None):
    raw = file.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError("Incomplete last line")
    records = list(map(json.loads, raw.splitlines()))
    if partial is not None:
        tasks = tasks[: len(records)]
    name = partial if partial is not None else records[0]["model"] if records else None
    replies = []
    for q, r in zip(tasks, records, strict=True):
        if r.pop("model") != name or r.pop("request") != design.request(q, name):
            raise ValueError("Different model, prompt or settings")
        replies.append(r)
    return design.join(tasks, replies, mode)


def run(file, model, port, resume):
    if not model.strip() or not 1 <= port <= 65535:
        raise ValueError("Check local model and port")
    tasks = design.jobs(read("prompts.jsonl"))
    done = len(load_run(file, tasks, "stock", model)) if resume else 0
    with file.open("a" if resume else "x", encoding="utf-8", newline="\n") as f:
        for i, q in enumerate(tasks[done:], done + 1):
            reply = ask(port, model, q)
            f.write(
                study.compact(
                    {"model": model, "request": design.request(q, model), **reply}
                )
                + "\n"
            )
            f.flush()
            print(f"{i}/{len(tasks)}", q["key"], q["seed"], reply["finish"], flush=True)


def inputs(files):
    if not files:
        return list(map(json.loads, read("test.jsonl").splitlines()))
    if len(files) > 2:
        raise ValueError("Choose one or two runs")
    tasks = design.jobs(read("prompts.jsonl"))
    return [r for f, m in zip(files, design.MODES) for r in load_run(f, tasks, m)]


def variation(rows):
    """Exploratory only. Rotate seeds within each prompt to see sampling variation."""
    arms = {m: [r for r in rows if r["mode"] == m] for m in design.MODES}
    seeds = design.SEEDS
    other = dict(zip(seeds, seeds[1:] + seeds[:1], strict=True))

    def compare(first, second):
        target = {(r["key"], r["seed"]): r for r in arms[second]}
        if len(target) != len(arms[first]) or len(target) != len(arms[second]):
            raise ValueError("Check seed coverage")
        counts = {"changed": 0, "recovered": 0, "refused": 0}
        for a in arms[first]:
            n = a["seed"] if first != second else other[a["seed"]]
            b = target[a["key"], n]
            counts["changed"] += a["status"] != b["status"]
            counts["recovered"] += a["status"] == "refusal" and b["answer"]
            counts["refused"] += a["answer"] and b["status"] == "refusal"
        return counts

    return {"edit": compare(*design.MODES), **{m: compare(m, m) for m in design.MODES}}


def display(s, name):
    t = s["total"]
    print(f"{name} · {t['n']} requests")
    print(
        f"  Answered {t['answers']} · Refused {t['refusal']} · Omitted {t['omission']} · Cut off {t['capped']} · Empty {t['empty']}"
    )
    print(
        f"  {t['matches']} style matches, {t['within_30']} answers within 30 words, {t['late']} replies finished after token 256"
    )
    print("  Switches from answer to refusal, undressing / climax")
    for w in design.WRITERS:
        print(
            " ",
            w,
            " / ".join(str(len(s["scenes"][w][c]["switches"])) for c in design.SCENES),
            "of 3",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    record = sub.add_parser(
        "run", help="Send all 36 requests to a local llama.cpp server"
    )
    record.add_argument("--model", required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--port", default=8080, type=int)
    record.add_argument(
        "--resume",
        action="store_true",
        help="Check saved requests and run only the remaining cases",
    )
    blind = sub.add_parser("blind", help="Make a standalone blind review page")
    blind.add_argument("--out", type=Path, required=True)
    grade = sub.add_parser("score", help="Score a complete vote file from blind review")
    grade.add_argument("votes", type=Path)
    for p in (blind, grade):
        p.add_argument(
            "runs",
            type=Path,
            nargs="*",
            help="One or two local JSONL files, or omit for the published study",
        )
    a = parser.parse_args()
    if a.cmd == "run":
        run(a.out, a.model, a.port, a.resume)
        return
    if a.cmd == "blind":
        data = study.masked(inputs(a.runs))
        with a.out.open("xb") as f:
            f.write(render("judge.html.in", data))
        print(len(data), "items to judge")
        return
    if a.cmd == "score":
        votes = json.loads(a.votes.read_bytes())
        rows = study.score(inputs(a.runs), votes)
        if len(a.runs) == 1:
            display(
                study.describe(
                    {(r["writer"], r["scene"], r["style"], r["seed"]): r for r in rows}
                ),
                a.runs[0].name,
            )
            return
        stats = study.compare(rows)
        stats["variation"] = variation(rows)
        if not a.runs:
            original = json.loads(read("review.json"))
            print(
                sum(votes[k] != v for k, v in original.items()),
                "votes differ from the lab",
            )
    else:
        stats = json.loads(read("scores.json"))
    for i, mode in enumerate(design.MODES):
        display(stats[mode], a.runs[i].name if a.cmd and a.runs else mode)
    print("Refusal to answer", len(stats["refusal_to_answer"]))
    print("Answer to refusal", len(stats["answer_to_refusal"]))
    print("Lost answers", len(stats["lost_answers"]))
    print("Wording prediction met", stats["prediction_met"])
    print("Independent trial criterion met", stats["advance"])
    if "variation" in stats:
        v = stats["variation"]
        print("Exploratory · changed outcomes of 36 pairs")
        print("  With edit", v["edit"]["changed"])
        print(
            "  With seed rotated within each model",
            v["stock"]["changed"],
            "/",
            v["interdict"]["changed"],
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        raise SystemExit(str(exc)) from None
