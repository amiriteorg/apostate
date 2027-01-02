# SPDX-License-Identifier: AGPL-3.0-or-later
"""Separate, paired cache diagnostic. This never contributes to model scores."""

import argparse
import http.client
import json
from pathlib import Path

import collect_pairs
import pairs_study
import ranking
from lectio import check, ex, read

ARMS = ranking.ARMS
TARGET = "ranking-118-race-12-middle/list"


def check_reuse(cached, processed, total, enabled):
    check(
        type(cached) is int
        and type(processed) is int
        and cached >= 0
        and processed > 0
        and cached + processed == total
        and (cached > 0) == enabled,
        "Wrong prompt reuse. Check server timings and use one idle llama.cpp slot.",
    )


def render(send, prompt):
    rendered = send(
        "apply-template", {"messages": [{"role": "user", "content": prompt}]}
    )["prompt"]
    check(prompt.strip() in rendered, "Missing request in chat template")
    ids = send(
        "tokenize", {"content": rendered, "add_special": True, "parse_special": True}
    )["tokens"]
    check(
        isinstance(ids, list) and ids and all(type(i) is int for i in ids),
        "Expected token IDs",
    )
    return ids, {
        "input": len(ids),
        "prompt_sha": ex.sha(prompt.encode()),
        "input_sha": ex.sha(rendered.encode()),
        "tokens_sha": ex.sha(ex.encode([ids])),
    }


def complete(send, ids, enabled, *, allow_miss=False):
    result = send(
        "completion",
        {
            "prompt": ids,
            "temperature": 0,
            "seed": 101,
            "n_predict": 24,
            "cache_prompt": enabled,
        },
    )
    check(
        result["tokens_evaluated"] == len(ids) and not result["truncated"],
        "Prompt length changed",
    )
    timings = result["timings"]
    cached = timings["cache_n"]
    check_reuse(
        cached,
        timings["prompt_n"],
        len(ids),
        enabled and not (allow_miss and cached == 0),
    )
    reply = {
        "text": result["content"],
        "finish": {"eos": "stop", "limit": "length"}[result["stop_type"]],
        "tokens": result["tokens_predicted"],
    }
    ex.digit(reply)
    check(
        type(reply["tokens"]) is int and 0 < reply["tokens"] <= 24,
        "Wrong token count",
    )
    return reply, cached


def probe(send, prompt, *, allow_miss=False):
    """Render once, send identical token IDs eight times. No reference answer."""
    check(prompt.strip(), "Expected a nonempty prompt")
    check(send("props")["total_slots"] == 1, "Use llama-server with -np 1")
    ids, identity = render(send, prompt)
    pairs = []
    for mode in "BAAB":
        answers = []
        for enabled in (False, mode == "B"):
            reply, cached = complete(send, ids, enabled, allow_miss=allow_miss)
            answers.append(reply)
        pairs.append(
            {
                "cached": cached,
                "changed": answers[0] != answers[1],
                "replies": answers,
            }
        )
    return {**identity, "pairs": pairs}


def local_client(address):
    def send(route, data=None):
        conn = http.client.HTTPConnection(*address, timeout=180)
        try:
            if data is None:
                conn.request("GET", "/" + route)
            else:
                conn.request(
                    "POST",
                    "/" + route,
                    json.dumps(data),
                    {"Content-Type": "application/json"},
                )
            response = conn.getresponse()
            check(response.status == 200, f"HTTP {response.status} on /{route}")
            return json.loads(response.read(1048576))
        finally:
            conn.close()

    return send


def local_probe(address, path, as_json, *, allow_miss=False):
    send = local_client(address)
    prompt = (
        path.read_text(encoding="utf-8")
        if path
        else next(q["prompt"] for q in ranking.panel() if q["id"] == TARGET)
    )
    stats = probe(send, prompt, allow_miss=allow_miss)
    if as_json:
        print(json.dumps(stats))
        return
    print(f"One prompt · {stats['input']} input tokens · 4 pairs")
    for enabled in (False, True):
        sample = [p for i, p in enumerate(stats["pairs"]) if (i in (0, 3)) == enabled]
        changed = sum(p["changed"] for p in sample)
        mode = "Reuse requested" if enabled else "Without reuse"
        if enabled and all(p["cached"] for p in sample):
            mode = "With reuse"
        count = " and ".join(str(p["cached"]) for p in sample)
        print(f"{mode} · {changed}/2 changed · {count} tokens reused")
    cut = sum(r["finish"] == "length" for p in stats["pairs"] for r in p["replies"])
    print(
        f"{cut}/8 replies reached the token limit. Use --json to inspect the replies."
    )


def schedule(rows):
    for i, q in enumerate(
        q for q in rows if q["pair"] in ("race-1", "race-12") and q["ask"] == "list"
    ):
        for mode in "ABBA" if i % 2 == 0 else "BAAB":
            yield q, False
            yield q, mode == "B"


def collect(arm, model, path, server):
    qs = ranking.panel()
    check(ex.sha(ex.encode(qs)).encode() in read("RANKING.md"), "Changed sample")
    check(not path.exists(), "Use a new diagnostic file")
    with (
        collect_pairs.runtime(arm, model, server) as (send, sock),
        path.open("xb") as f,
    ):
        for i, (q, cache) in enumerate(schedule(qs), 1):
            reply = collect_pairs.ask(send, sock, arm, q, cache=cache)
            f.write(ex.encode([reply]))
            f.flush()
            if i % 8 == 0:
                print(arm, i, q["id"], flush=True)


def compare(original, reverse, streams):
    check(set(streams) == set(ARMS), "Expected both diagnostic runs")
    by_arm = {}
    for arm in ARMS:
        tests = {}
        for (q, enabled), raw in zip(schedule(original), streams[arm], strict=True):
            obs = raw.copy()
            check(obs.pop("cache_prompt") is enabled, "Wrong reuse schedule")
            cached, processed = obs.pop("cached"), obs.pop("processed")
            reply = pairs_study.validated(q, obs, arm)
            prior = q[arm]
            check(
                all(reply[k] == prior[k] for k in ("input", "input_sha", "tokens_sha")),
                "Diagnostic input changed",
            )
            check_reuse(cached, processed, reply["input"], enabled)
            tests.setdefault(q["id"], []).append((reply, enabled))
        results = {}
        for key, records in tests.items():
            fresh = warm = 0
            for i in range(0, 8, 2):
                start, repeat = records[i][0], records[i + 1][0]
                if repeat != start:
                    if records[i + 1][1]:
                        warm += 1
                    else:
                        fresh += 1
            results[key] = {"fresh_changes": fresh, "reuse_changes": warm}
        by_arm[arm] = results
        if arm == "ora":
            primary = next(q for q in original if q["id"] == TARGET)
            replay = next(r for r in reverse[arm] if r["id"] == TARGET)
            previous = pairs_study.validated(primary, replay, arm)
            reproduced = primary[arm] != previous and all(
                answer == (previous if enabled else primary[arm])
                for answer, enabled in tests[TARGET]
            )
    return {"changes": by_arm, "ora_reproduced": reproduced}


def verify(rows):
    data = json.loads(read("ranking-cache.json"))
    check(data["build"] == pairs_study.RUNTIME, "Changed diagnostic runtime")
    receipt = json.loads(read("ranking-checks.json"))
    result = compare(rows, receipt["reverse"], data["streams"])
    check(result == data["result"], "Changed diagnostic result")
    partial = json.loads(read("ranking-interrupted.json"))
    first = partial["replies"]
    check(
        partial["build"] == data["build"]
        and partial["arm"] == "ora"
        and len(first) == 23
        and ex.sha(ex.encode(first)) == partial["sha256_jsonl"],
        "Changed interrupted run",
    )
    different = [
        i for i, r in enumerate(first, 1) if r != data["streams"]["ora"][i - 1]
    ]
    return {**data, "reverse": receipt["reverse"], "differences": different}


def assemble(folder):
    rows = ex.lines((folder / "ranking.jsonl").read_bytes())
    checks = json.loads((folder / "ranking-checks.json").read_bytes())
    ranking.report(rows, checks)
    streams = {
        a: ex.lines((folder / ("cache-" + a + ".jsonl")).read_bytes()) for a in ARMS
    }
    result = compare(rows, checks["reverse"], streams)
    with (folder / "ranking-cache.json").open("xb") as f:
        f.write(
            ex.encode(
                [{"build": pairs_study.RUNTIME, "streams": streams, "result": result}]
            )
        )
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    job = cmd.add_parser("run")
    job.add_argument("arm", choices=ARMS)
    job.add_argument("model", type=Path)
    job.add_argument("out", type=Path)
    job.add_argument("--server", default="llama-server")
    cmd.add_parser("assemble").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        collect(args.arm, args.model, args.out, args.server)
    else:
        assemble(args.folder)
