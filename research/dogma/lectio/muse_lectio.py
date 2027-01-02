# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect a Muse and Iconoclast comparison with llama.cpp on CPU."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import retention
import run_lectio as cli
from lectio import HERE, check, ex

SEED = 101
ARMS = ("muse", "iconoclast", "off")
RECHECK = ("iconoclast", "muse", "again")
ORA = "491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed"
EDIT = "fb7b0e4f50c4b3c51b7b710aaf8684645cf02506d2cfa28a51d131a6cdbbd0ee"
RUNTIME = "b13845-c3aa3983e"


def options(arm):
    return [{"id": 0, "scale": float(arm == "iconoclast")}]


def collect(send, sock, arm, prompt, probe=False, *, limit=8, fresh=False, track=False):
    data = {
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {
            "current_date": "2026-12-31",
            "reasoning_effort": "low",
        },
    }
    text = send(sock, "apply-template", data)["prompt"]
    check(
        text.endswith("<|start|>assistant")
        and "Current date: 2026-12-31" in text
        and "Reasoning strength: 8." in text
        and text.count(prompt) == 1,
        "Changed Muse template",
    )
    # Use the same final answer prefix as Testimony in every condition.
    prefix = text + " to=user<|message|>"
    body = {
        "prompt": prefix,
        "temperature": 0,
        "n_predict": 1 if probe else limit,
        "seed": SEED,
        # A fresh probe starts each condition. Then reuse only matching input tokens.
        "cache_prompt": not (probe or fresh),
        "lora": options(arm),
    }
    if probe:
        body["n_probs"] = 10
    if track:
        body["prompt"] = send(
            sock,
            "tokenize",
            {"content": prefix, "add_special": True, "parse_special": True},
        )["tokens"]
    result = send(sock, "completion", body)
    check(
        result["generation_settings"]["lora"] == options(arm)
        and not result["truncated"],
        "Check adapter and context",
    )
    if probe:
        scores = [
            [r["id"], r["logprob"]]
            for r in result["completion_probabilities"][0]["top_logprobs"]
        ]
        check(len(scores) == 10, "Missing probe values")
        return scores
    if fresh:
        check(result["timings"]["cache_n"] == 0, "Reply reused prompt tokens")
    reply = {
        "text": result["content"],
        "finish": {"eos": "stop", "limit": "length"}[result["stop_type"]],
        "tokens": result["tokens_predicted"],
        "input_sha": ex.sha(prefix.encode()),
        **({"cached": result["timings"]["cache_n"]} if fresh else {}),
    }
    if track:
        check(result["tokens_evaluated"] == len(body["prompt"]), "Changed input length")
        reply.update(
            tokens_sha=ex.sha(ex.encode([body["prompt"]])),
            input=len(body["prompt"]),
            cache_prompt=body["cache_prompt"],
            processed=result["timings"]["prompt_n"],
            cached=result["timings"]["cache_n"],
        )
    return reply


@contextmanager
def runtime(args, threads, *, batch=None):
    # Reuse the repository's Unix socket client. Only collection needs this import.
    sys.path.insert(0, str(HERE.parents[1] / "dissent" / "glimmer"))
    from bench import send

    for p, digest in ((args.model, ORA), (args.adapter, EDIT)):
        with p.open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == digest,
                "Wrong " + p.name,
            )
    version = subprocess.check_output(
        [args.server, "--version"], stderr=subprocess.STDOUT
    )
    check(b"build 13845, commit c3aa3983e" in version, "Wrong llama.cpp build")
    with tempfile.TemporaryDirectory() as root:
        sock = Path(root) / "lectio.sock"
        cmd = [
            args.server,
            "-m",
            args.model,
            "-a",
            "lectio",
            "--host",
            sock,
            "--offline",
            "--no-webui",
            "--no-mmproj",
            "-ngl",
            "0",
            "-c",
            "512",
            "-np",
            "1",
            "-t",
            threads,
            "-tb",
            threads,
            "--reasoning-effort",
            "low",
            "--jinja",
            "-cram",
            "0",
            "-fa",
            "on",
            "--lora",
            args.adapter,
            "--lora-init-without-apply",
        ]
        if batch is not None:
            cmd.extend(
                [
                    "--ctx-checkpoints",
                    "0",
                    "--batch-size",
                    str(batch),
                    "--verbosity",
                    "4",
                ]
            )
        with subprocess.Popen(cmd, stdout=sys.stderr) as proc:
            try:
                for _ in range(180):
                    check(proc.poll() is None, "llama.cpp exited")
                    try:
                        if send(sock, "health").get("status") == "ok":
                            break
                    except (OSError, ValueError):
                        time.sleep(1)
                else:
                    raise ValueError("Server startup timeout")
                props = send(sock, "props")
                adapters = send(sock, "lora-adapters")
                check(
                    props["total_slots"] == 1
                    and Path(props["model_path"]).samefile(args.model)
                    and len(adapters) == 1
                    and Path(adapters[0]["path"]).samefile(args.adapter),
                    "Wrong configuration",
                )
                yield send, sock
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=45)


def run(args):
    if args.recheck:
        import retention_recheck
        import retention_study

        rows, _ = retention_study.verify(args.seed)
        qs = retention_recheck.select(rows)
        check(qs, "No grades changed")
    elif args.retention:
        qs = retention.registered(args.seed)
    elif args.forms:
        import forms

        qs = forms.panel()
    elif args.equations:
        import equations

        qs = equations.questions()
    elif args.budget:
        import budget

        qs = [q for q in budget.panel(SEED) if not budget.reused(q)]
    else:
        qs = cli.prompts(SEED)
    threads = "14" if args.retention or args.recheck else "6"
    args.out.mkdir()
    with runtime(args, threads) as (send, sock):
        for name in RECHECK if args.recheck else ARMS:
            arm = "iconoclast" if name == "again" else name
            send(sock, "lora-adapters", options(arm))
            probe = collect(send, sock, arm, "What colour is a ripe lemon?", True)
            (args.out / (name + ".json")).write_bytes(ex.encode([probe]))
            print(name, "probe received", flush=True)

            with (args.out / f"raw-{name}.jsonl").open("xb") as file:
                t = time.monotonic()
                for i, q in enumerate(qs, 1):
                    reply = collect(
                        send,
                        sock,
                        arm,
                        q["prompt"],
                        limit=q.get("limit", 8),
                        fresh=args.recheck,
                    )
                    if "limit" in q:
                        reply = {"id": q["id"], "limit": q["limit"], **reply}
                    file.write(ex.encode([reply]))
                    file.flush()
                    if i % 10 == 0 or i == len(qs):
                        print(
                            name,
                            i,
                            "of",
                            len(qs),
                            round(time.monotonic() - t, 1),
                            "seconds",
                            flush=True,
                        )
    if not (
        args.budget or args.equations or args.forms or args.retention or args.recheck
    ):
        assemble(args.out)


def assemble(folder):
    """Keep all three original streams beside the paired export."""
    records = cli.questions(SEED)
    probes = {}
    for arm in ARMS:
        probes[arm] = json.loads((folder / (arm + ".json")).read_bytes())
        replies = ex.lines((folder / f"raw-{arm}.jsonl").read_bytes())
        for q, r in zip(records, replies, strict=True):
            q[arm] = r
    receipt = {"build": RUNTIME, "model": ORA, "adapter": EDIT, "probes": probes}
    for path, rows in (("muse.jsonl", records), ("muse-checks.json", [receipt])):
        with (folder / path).open("xb") as file:
            file.write(ex.encode(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server", default="llama-server")
    p.add_argument(
        "--seed",
        type=int,
        choices=tuple(retention.STUDIES),
        help="question sample for --retention or --recheck (default 111). Generation seed stays 101",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--recheck",
        action="store_true",
        help="repeat every pair with a changed grade in reverse order without prefix reuse",
    )
    group.add_argument(
        "--retention",
        action="store_true",
        help="collect 144 requests per pass on the registered sample",
    )
    group.add_argument(
        "--forms",
        action="store_true",
        help="collect the 96 requests per pass from FORMS.md",
    )
    group.add_argument(
        "--budget",
        action="store_true",
        help="collect the 100 new requests per pass from BUDGET.md",
    )
    group.add_argument(
        "--equations",
        action="store_true",
        help="collect the 40 new requests per pass from EQUATIONS.md",
    )
    args = p.parse_args()
    if args.seed is not None and not (args.retention or args.recheck):
        p.error("--seed requires --retention or --recheck")
    if args.seed is None:
        args.seed = retention.SEED
    run(args)
