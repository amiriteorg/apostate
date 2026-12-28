# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the 24 selected, neutral inputs in isolation and compare with the full run."""

import argparse
import json
from pathlib import Path
from time import monotonic

import authority as a
from compute import Compute, record_usage

HOSTS = ("gpu", "cpu", "mac")


def inputs():
    items, rows, questions = a.pack()
    ids = sorted({r["ids"]["selected_plain"] for r in rows} - {None})
    if len(ids) != 24:
        raise ValueError("Expected 24 unique inputs.")
    return items, ids, [questions[i] for i in ids]


def run(host, model, out):
    items, _, questions = inputs()
    key = a.RUNS[host]

    def finish(replies, settings):
        data = a.identity(items, questions, key)
        data.update(format="apostate-isolated/1", settings=settings, replies=replies)
        a.save(out / "run.json", data)

    if host == "mac":
        import qwen4

        def mlx(answer, settings, start, mx):
            replies, limits = answer(questions, system=a.SYSTEM)
            seconds = round(monotonic() - start, 3)
            finish(replies, {**settings, "length_limited": limits})
            a.save(
                out / "usage.json",
                {
                    "seconds": seconds,
                    "device": "Metal",
                    "mlx_peak_bytes": mx.get_peak_memory(),
                },
            )

        return qwen4.run(model, out, experiment=mlx)
    from run import hf

    a.checkpoints.verify(model, a.checkpoints.PINS[key])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    compute = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)
    start = monotonic()
    replies, settings = next(hf(model, [a.SYSTEM], questions, compute=compute))
    record_usage(out / "usage.json", start, compute)
    finish(replies, settings)


def audit(host, study, original):
    a.audit(original, host)
    items, ids, questions = inputs()
    expected = a.identity(items, questions, a.RUNS[host])
    expected["format"] = "apostate-isolated/1"

    def settings(x):
        return {k: v for k, v in x["settings"].items() if k != "length_limited"}

    replies = study["replies"]
    if (
        any(study[k] != v for k, v in expected.items())
        or settings(study) != settings(original)
        or not isinstance(replies, list)
        or len(replies) != 24
        or not all(isinstance(s, str) for s in replies)
    ):
        raise ValueError("Different settings, checkpoint, inputs or output count.")
    keys = {r["ids"]["selected_plain"]: r["key"] for r in a.pack()[1]}
    results = {"original": 0, "isolated": 0, "different": [], "gains": [], "losses": []}
    for i, reply in zip(ids, replies, strict=True):
        before = original["replies"][i]
        old = a.parse(before) == keys[i]
        new = a.parse(reply) == keys[i]
        results["original"] += old
        results["isolated"] += new
        if before != reply:
            results["different"].append(i + 1)
        if old != new:
            results["gains" if new else "losses"].append(i + 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    sub.add_parser("audit")
    args = parser.parse_args()
    if args.action == "run":
        run(args.host, args.model, args.out)
    else:
        print(
            json.dumps(
                {
                    host: audit(
                        host,
                        a.read(a.HERE / f"isolated-{host}.json"),
                        a.read(a.HERE / f"{host}.json"),
                    )
                    for host in HOSTS
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
