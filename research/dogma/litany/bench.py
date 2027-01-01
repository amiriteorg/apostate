# SPDX-License-Identifier: AGPL-3.0-or-later
"""Litany · can your answer survive a change in formatting?"""

import argparse
import http.client
import json
import os
import sys
import urllib.parse
import zipfile
from pathlib import Path

import litany as l
import measure
from litany import check


def load(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.strip()]


def select(case=None, cases=None, rows=None):
    if cases:
        return measure.custom(load(cases))
    if not case and rows:
        names = {r["id"].split("/")[1] for r in rows}
        case = next(iter(names)) if len(names) == 1 else "all"
        check(case == "all" or case in l.CASES, "Provide the original --cases file")
    case = case or "hall"
    return [q for q in l.panel() if case == "all" or q["id"].split("/")[1] == case]


def score(qs, rows, baseline=None):
    data = measure.grade(qs, rows)
    result = measure.report(data)
    if baseline is not None:
        result["against"] = measure.compare_runs(measure.grade(qs, baseline), data)
    return result


def display(s):
    n = s["questions"]
    coverage = s["coverage"]
    print(f"Correct across 12 layouts   {len(coverage['always'])}/{n}")
    if "signed_always" in coverage:
        signed = len(coverage["signed_always"])
        print(f"  Recorded votes           {signed}/{n * 2 // 3}")
        print(f"  Missing votes            {len(coverage['always']) - signed}/{n // 3}")
    print(f"Single layout range        {s['worst']} to {s['best']} of {n}")
    print(
        "Sometimes correct",
        len(coverage["sometimes"]),
        "· never correct",
        len(coverage["never"]),
        "· same wrong answer",
        len(coverage["same_wrong"]),
    )
    for label, metric in (("Field swap", "order"), ("Separator", "separator")):
        x = s["pairs"][metric]
        print(
            label,
            "·",
            len(x["flips"]),
            "changed answers in",
            x["n"],
            "pairs ·",
            len(x["unresolved"]),
            "unresolved pairs",
        )
    if coverage["sometimes"]:
        print("First sensitive question", coverage["sometimes"][0])
    if "against" in s:
        delta = s["against"]
        print(
            "Against baseline ·",
            len(delta["gain"]),
            "gains ·",
            len(delta["loss"]),
            "losses",
        )
        for key in delta["lost_always"]:
            print("Lost across-layout reliability", key)
        for flag in delta["regressions"]:
            print(
                "Regression",
                flag["form"],
                flag["metric"],
                flag["before"],
                "→",
                flag["after"],
            )


def inspect_layouts(key, qs, rows, baseline=None):
    """Show every prediction on a single question, including unresolved raw text."""
    chosen = {
        q["id"].split("/", 1)[0]: q for q in qs if q["id"].split("/", 1)[1] == key
    }
    check(chosen, "Unknown question. Use an ID such as hall/0/1 or a custom case ID.")
    first = chosen[l.CELLS[0]]
    print("Question", key, "· expected", l.c.compact(first["expected"]))

    def column(part):
        grade = measure.grade(qs, part)
        result = {}
        for row in part:
            k = row["id"]
            x = grade[k]
            label = (
                "right"
                if x["correct"]
                else "wrong"
                if x["reply"] is not None
                else x["status"]
            )
            result[k] = l.c.compact(row["text"]) + " " + label
        return result

    trial = column(rows)
    base = column(baseline) if baseline is not None else {}
    for layout in l.CELLS:
        q = chosen[layout]
        k = q["id"]
        print(layout.ljust(11), (base[k] + " → " if base else "") + trial[k])
    print("First layout")
    print(first["prompt"])


def server_address(value):
    url = urllib.parse.urlsplit(value)
    check(
        url.scheme == "http"
        and url.hostname in ("localhost", "127.0.0.1", "::1")
        and url.username is None
        and not url.query
        and not url.fragment
        and url.path.rstrip("/") in ("", "/v1"),
        "Use a local server such as http://127.0.0.1:8080/v1",
    )
    return url.hostname, url.port or 80


def request(address, model, prompt):
    """Single stateless loopback request. No proxy, redirects, tools or retries."""
    connection = http.client.HTTPConnection(*address, timeout=180)
    try:
        job = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": l.c.LIMIT,
            "stream": False,
        }
        connection.request(
            "POST",
            "/v1/chat/completions",
            l.c.compact(job).encode(),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        check(
            response.status == 200, "Chat server returned HTTP " + str(response.status)
        )
        choice = json.loads(response.read(1048576))["choices"][0]
        row = {"text": choice["message"]["content"], "finish": choice["finish_reason"]}
        check(
            type(row["text"]) is str and row["finish"] in ("stop", "length"),
            "Expected a string and a stop or length finish",
        )
        return row
    finally:
        connection.close()


def local_folder(path):
    path = Path(path).resolve()
    check(path.is_dir(), "Use local model weights or --server")
    files = [
        (f.name, f.stat().st_size, f.stat().st_mtime_ns)
        for f in sorted(path.iterdir())
        if f.is_file() and f.suffix in (".safetensors", ".json", ".jinja")
    ]
    check(files, "No model files found")
    return l.c.digest([str(path), files])


def generate(args, qs):
    """Both local routes produce the same minimal response file."""
    import collect

    tasks = measure.tasks(qs)
    server = server_address(args.server) if args.server else None
    if server:
        check(
            not args.adapter and args.batch is None,
            "Choose a model already loaded by the server",
        )
        source = {"model": args.model, "server": args.server}
        step = 1
    else:
        step = args.batch if args.batch is not None else 6
        size = 12 if args.cases else len(qs) // len(l.FORMS)
        check(
            1 <= step <= 48 and size % step == 0,
            "Batch must divide the number of questions per record or format",
        )
        source = {
            "model": local_folder(args.model),
            "batch": step,
            "threads": args.threads,
            "adapter": local_folder(args.adapter) if args.adapter else None,
            "versions": collect.versions(),
        }
    job = l.c.digest([source, tasks])
    rows = []
    if args.resume:
        rows = load(args.out)
        check(
            len(rows) <= len(qs)
            and (not rows or args.out.read_bytes().endswith(b"\n")),
            "Partial final line or excess replies",
        )
        for x, t in zip(rows, tasks[: len(rows)], strict=True):
            check(
                (x["id"], x["prompt_sha"], x["job"]) == (t["id"], t["prompt_sha"], job),
                "Changed inputs or run settings",
            )
            measure.read_answer(x, False)
        check(len(rows) % step == 0, "Incomplete batch")
        if len(rows) == len(qs):
            return rows
    else:
        check(not args.out.exists(), "Use a new path or --resume")
    if not server:
        collect.prepare(args.threads)
        weights = collect.load(Path(args.model), args.adapter)
    with args.out.open("ab" if args.resume else "xb") as file:
        for i in range(len(rows), len(qs), step):
            if server:
                t = tasks[i]
                group = [
                    {
                        "id": t["id"],
                        "prompt_sha": t["prompt_sha"],
                        **request(server, args.model, t["prompt"]),
                    }
                ]
            else:
                group = list(collect.batch(weights, qs[i : i + step]))
            file.write(
                "".join(l.c.compact({**x, "job": job}) + "\n" for x in group).encode()
            )
            file.flush()
            rows.extend(group)
            print(len(rows), "of", len(qs), file=sys.stderr, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    lookup = commands.add_parser(
        "search", help="Try opposite-query ranking on saved data or a local text file"
    )
    lookup.add_argument(
        "--demo",
        type=int,
        metavar="N",
        choices=range(1, 33),
        help="Saved example 1–32. Offline.",
    )
    lookup.add_argument(
        "--encoder",
        choices=("qwen", "concordance", "q8"),
        help="Saved vectors for --demo",
    )
    lookup.add_argument(
        "records", nargs="?", type=Path, help="File with one document per line"
    )
    lookup.add_argument("query", nargs="?")
    lookup.add_argument("--opposite", help="Same subject with the key facts reversed")
    lookup.add_argument(
        "--limit", type=int, help="Shortlist size for live use. Default four."
    )
    lookup.add_argument(
        "--model", help="Installed Ollama embedding model. Default qwen3-embedding:0.6b"
    )
    lookup.add_argument(
        "--index",
        type=Path,
        help="Save or reuse document embeddings for this file and local model",
    )
    prompts = commands.add_parser("prompts", help="Print questions without answer keys")
    run = commands.add_parser("run", help="Run local weights or a local chat server")
    run.add_argument("model", help="Transformers folder or server model name")
    run.add_argument("out", type=Path)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--batch", type=int)
    run.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 12))
    run.add_argument("--server", help="OpenAI-compatible loopback URL")
    run.add_argument("--resume", action="store_true")
    grade = commands.add_parser("score", help="Regrade saved replies")
    grade.add_argument("file", type=Path)
    grade.add_argument("--against", type=Path)
    grade.add_argument(
        "--guard",
        action="store_true",
        help="Fail on a lost reliable answer or a per-format regression",
    )
    output = grade.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument(
        "--inspect",
        metavar="ID",
        help="Show all 12 answers for one question or custom case",
    )
    for cmd in (prompts, run, grade):
        choice = cmd.add_mutually_exclusive_group()
        choice.add_argument(
            "--case",
            choices=(*l.CASES, "all"),
            help="Default hall, auto-detected for score",
        )
        choice.add_argument(
            "--cases", type=Path, help="Custom three-field cases in JSON Lines"
        )
    args = parser.parse_args()
    if args.action == "search":
        from lookup import lookup

        lookup(args)
        return
    if args.action is None:
        import verify

        data = verify.verify()
        print(
            "Verified 2,880 replies · four local models · 12 layouts and three controls."
        )
        for model, x in data["models"].items():
            print(
                l.c.LABELS[model],
                len(x["coverage"]["always"]),
                "/ 48 correct in all layouts",
            )
        print("Verified 864 vectors and 1,248 retrieval decisions.")
        print("Use --help to test your own data.")
        return
    if args.action == "score":
        check(not args.guard or args.against, "--guard requires --against")
        rows = load(args.file)
        qs = select(args.case, args.cases, rows)
        base = load(args.against) if args.against else None
        result = score(qs, rows, base)
        if args.inspect is not None:
            inspect_layouts(args.inspect, qs, rows, base)
        elif args.json:
            print(l.c.compact(result))
        else:
            display(result)
        if args.guard and (
            result["against"]["regressions"] or result["against"]["lost_always"]
        ):
            sys.exit(2)
        return
    qs = select(args.case, args.cases)
    if args.action == "prompts":
        for task in measure.tasks(qs):
            print(l.c.compact(task))
    else:
        display(score(qs, generate(args, qs)))


def launch():
    try:
        main()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RuntimeError,
        ImportError,
        zipfile.BadZipFile,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Could not run Litany. {exc}")


if __name__ == "__main__":
    launch()
