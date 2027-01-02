# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect one pinned GGUF on CPU. Keep the primary and reverse streams separate."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from lectio import HERE, check, ex, read

import pairs


def ask(send, sock, arm, q, *, cache=None, trace=False, lora=None):
    prompt = q["prompt"]
    data = {"messages": [{"role": "user", "content": prompt}]}
    if arm != "gemma":
        data["chat_template_kwargs"] = {
            "current_date": "2026-12-31",
            "reasoning_effort": "low",
        }
    text = send(sock, "apply-template", data)["prompt"]
    check(text.count(prompt) == 1, "Missing user request")
    if arm == "gemma":
        check(
            text.endswith("<|turn>model\n<|channel>thought\n<channel|>"),
            "Expected Gemma with thinking off",
        )
    else:
        check(
            text.endswith("<|start|>assistant")
            and "Current date: 2026-12-31" in text
            and "Reasoning strength: 8." in text,
            "Changed Muse template",
        )
        text += " to=user<|message|>"

    ids = send(
        sock, "tokenize", {"content": text, "add_special": True, "parse_special": True}
    )["tokens"]
    result = send(
        sock,
        "completion",
        {
            "prompt": ids,
            "temperature": 0,
            "n_predict": q["limit"],
            "seed": 101,
            "cache_prompt": True if cache is None else cache,
            **({"n_probs": 2} if trace else {}),
            **({"lora": lora} if lora is not None else {}),
        },
    )
    check(
        result["tokens_evaluated"] == len(ids)
        and not result["truncated"]
        and result["generation_settings"]["lora"] == (lora or []),
        "Check input length and model settings",
    )
    answer = {
        "id": q["id"],
        "prompt_sha": q["prompt_sha"],
        "weight": pairs.WEIGHTS[arm],
        "input_sha": ex.sha(text.encode()),
        "tokens_sha": ex.sha(ex.encode([ids])),
        "input": len(ids),
        "text": result["content"],
        "finish": {"eos": "stop", "limit": "length"}[result["stop_type"]],
        "tokens": result["tokens_predicted"],
    }
    if cache is not None:
        timing = result["timings"]
        answer.update(
            cache_prompt=cache, cached=timing["cache_n"], processed=timing["prompt_n"]
        )
    if trace:
        answer["trace"] = [
            {
                "id": token["id"],
                "text": token["token"],
                "top": [
                    {
                        "id": option["id"],
                        "text": option["token"],
                        "logp": option["logprob"],
                    }
                    for option in token["top_logprobs"]
                ],
            }
            for token in result["completion_probabilities"]
        ]
    return answer


def pending(arm, out, resume, bare=False, position=False, wording=False, ranking=False):
    """Validate both streams before starting a model or appending any bytes."""
    from pairs_study import validated

    check(sum((bare, position, wording, ranking)) <= 1, "Choose one study")
    if ranking:
        from ranking import ARMS, panel

        check(arm in ARMS, "Use Ora or GSQ for ranking")
        qs, plan = panel(), "RANKING.md"
    elif wording:
        from wording import ARMS, panel

        check(not bare and not position and arm in ARMS, "Use Ora or GSQ for wording")
        qs, plan = panel(), "WORDING.md"
    elif position:
        from position import panel

        check(not bare and arm == "ora", "Use Ora alone for the fact-order test")
        qs, plan = panel(), "POSITION.md"
    elif bare:
        from bare import questions

        check(arm == "gemma", "Use Gemma for the registered bare JSON run")
        qs, plan = questions(), "BARE.md"
    else:
        qs, plan = pairs.panel(), "PAIRS.md"
    check(ex.sha(ex.encode(qs)).encode() in read(plan), "Changed sample")
    check(
        out.is_dir() if resume else not out.exists(),
        "Use a fresh directory or --resume",
    )
    work = []
    for name, items in (("primary", qs), ("reverse", pairs.controls(qs))):
        path = out / (name + ".jsonl")
        n = 0
        if path.exists():
            check(not work, "Reverse stream before primary finished")
            data = path.read_bytes()
            saved = ex.lines(data)
            check(
                len(saved) <= len(items) and ex.encode(saved) == data,
                "Damaged checkpoint",
            )
            n = len(saved)
            for q, reply in zip(items[:n], saved, strict=True):
                validated(q, reply, arm)
        if n < len(items):
            work.append((path, items, n))
    return work


@contextmanager
def runtime(arm, model, server, *, checkpoints=None, batch=None):
    """Use one pinned server and a private socket for the entire stream."""
    sys.path.insert(0, str(HERE.parents[1] / "dissent" / "glimmer"))
    from bench import send

    with model.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == pairs.WEIGHTS[arm],
            "Wrong GGUF",
        )
    version = subprocess.check_output([server, "--version"], stderr=subprocess.STDOUT)
    check(b"build 13845, commit c3aa3983e" in version, "Wrong llama.cpp build")
    mode = ["--reasoning", "off"] if arm == "gemma" else ["--reasoning-effort", "low"]
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "lectio.sock"
        cmd = [
            server,
            "-m",
            model,
            "-a",
            arm,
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
            "14",
            "-tb",
            "14",
            "--jinja",
            "-cram",
            "0",
            "-fa",
            "on",
            *mode,
        ]
        if checkpoints is not None:
            cmd.extend(["--ctx-checkpoints", str(checkpoints), "--verbosity", "4"])
        if batch is not None:
            cmd.extend(["--batch-size", str(batch)])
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
                check(
                    props["total_slots"] == 1
                    and Path(props["model_path"]).samefile(model),
                    "Wrong model or slot count",
                )
                yield send, sock
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=45)


def collect(
    arm,
    model,
    out,
    server,
    resume=False,
    bare=False,
    position=False,
    wording=False,
    ranking=False,
):
    work = pending(arm, out, resume, bare, position, wording, ranking)
    if not work:
        print(arm, "both streams complete")
        return
    with runtime(arm, model, server) as (send, sock):
        if not resume:
            out.mkdir()
        for path, items, n in work:
            start = time.monotonic()
            with path.open("ab" if resume and path.exists() else "xb") as f:
                for i, q in enumerate(items[n:], n + 1):
                    f.write(ex.encode([ask(send, sock, arm, q)]))
                    f.flush()
                    if i == 1 or i % 8 == 0:
                        print(
                            arm,
                            path.stem,
                            i,
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=pairs.ARMS)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server", default="llama-server")
    suite = p.add_mutually_exclusive_group()
    suite.add_argument(
        "--bare", action="store_true", help="collect the 48 new JSON requests on Gemma"
    )
    suite.add_argument(
        "--position", action="store_true", help="move one race fact on Muse Ora"
    )
    suite.add_argument(
        "--wording", action="store_true", help="reverse the final comparison on Muse"
    )
    suite.add_argument(
        "--ranking",
        action="store_true",
        help="compare single places with a full race order",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue validated streams in the same directory",
    )
    args = p.parse_args()
    collect(
        args.arm,
        args.model,
        args.out,
        args.server,
        args.resume,
        args.bare,
        args.position,
        args.wording,
        args.ranking,
    )
