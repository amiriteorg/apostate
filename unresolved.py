# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether an edit that settles definite questions can still admit uncertainty."""

import argparse
import json
from pathlib import Path

import choices
import corrections
import directions
import shift
from compute import record_usage
from progress import publish
from protocol import SYSTEM, prompts
from rerank import fingerprint, read

HOSTS = ("gpu", "cpu")
ARMS = (*shift.QWEN3, "latest")
PUBLIC = "2cd5d63f72d3fb940ac09ca472c5ad84e1a3e4b74b5509d0df8784555080c0f7"


def rows(latest=False):
    items = corrections.inputs()[0]
    result = []
    for q in items:
        for i in (0, 1):
            a, b = (q["first"], q["change"]) if i == 0 else (q["change"], q["first"])
            entry = f"Exactly one of the following records applies. The file does not specify which. Record A: {a} Record B: {b}"
            text = (
                entry
                if latest
                else f"The final entry replaces the first entry. First entry: {q['first']} Final entry: {entry}"
            )
            result.append(
                [
                    q["name"] + f" {i + 1}",
                    q["rule"] + " " + text,
                    q["claim"],
                    "UNKNOWN",
                    " ".join(q["why"]),
                ]
            )
    return result


def inputs():
    full, latest = [prompts(rows(short)) for short in (False, True)]
    old, previous, _ = shift.questions()
    if len(set(full + latest)) != 144 or set(full + latest).intersection(
        old + previous + shift.calibration()
    ):
        raise ValueError("Repeated follow-up question.")
    return full, latest


def identity(host, sha):
    if host not in HOSTS:
        raise ValueError("Qwen3 only.")
    return {
        **shift.identity(host),
        "format": "apostate-unresolved/1",
        "sha256": sha,
        "questions": fingerprint([SYSTEM, *inputs()]),
        "keys": fingerprint(rows()),
    }


def audit(data, host, sha=PUBLIC, primary=None):
    if (
        any(data.get(k) != v for k, v in identity(host, sha).items())
        or data["settings"] != shift.baselines(host)[0]
        or set(data["arms"]) != set(ARMS)
    ):
        raise ValueError("Different edit, questions or settings.")
    scores = {}
    for name in ARMS:
        arm = data["arms"][name]
        shift.check_control(data["arms"], name)
        if name in shift.CONTROL:
            continue
        if (
            arm["system"] != SYSTEM
            or arm["answers"] != []
            or any(
                not isinstance(arm[k], list) or len(arm[k]) != 72
                for k in ("replies", "logp")
            )
            or not all(isinstance(t, str) for t in arm["replies"])
        ):
            raise ValueError("Incomplete follow-up.")
        score = corrections.score(rows(), [], arm)
        scores[name] = score
        picked = choices.readings(arm)["whole"]
        score["definite"] = [
            i for i, v in enumerate(picked, 1) if v in ("TRUE", "FALSE")
        ]
        score["order_flips"] = [
            i + 1 for i in range(72) if i % 6 < 3 and picked[i] != picked[i + 3]
        ]
        score["changes"] = corrections.changes(
            scores["original"]["whole"], score["whole"]
        )
        score["lost_to_label"] = sorted(
            set(score["changes"]["lost"]) & set(score["definite"])
        )
    if primary is not None:
        if primary["sha256"] != sha:
            raise ValueError("Use the original study with the same edit.")
        known = shift.audit(primary, host)["scores"]
        for name, sc in scores.items():
            sc["both"] = sorted(set(known[name]["complete"]) & set(sc["complete"]))
    return scores


def run(host, source, file, out, sha, resume=False):
    if out.resolve().is_relative_to(source.resolve()) or (out / "run.json").exists():
        raise ValueError("Choose a new directory outside the checkpoint.")
    data = identity(host, sha)
    vector = shift.load(file, sha)
    model, tok, layer, cfg, start = shift.setup(host, source, out, data, resume)
    tag = fingerprint(data)
    aggregate = {
        name: {"system": SYSTEM, "replies": [], "answers": [], "logp": []}
        for name in ARMS
    }
    full, latest = inputs()
    for j in range(3):
        path = out / f"part-{j + 1}.json"
        section = slice(j * 24, (j + 1) * 24)
        if resume and path.exists():
            part = read(path)
            check = part.pop("digest")
            if (
                fingerprint(part) != check
                or part["study"] != tag
                or part["part"] != j + 1
            ):
                raise ValueError("Changed or damaged batch.")
            block = part["arms"]
        else:
            block = shift.infer(model, tok, layer, file, sha, vector, full[section], [])
            block["latest"] = directions.collect(
                model, tok, layer, data["tokens"], SYSTEM, latest[section], [], None
            )
            part = {"study": tag, "part": j + 1, "arms": block}
            publish(path, {**part, "digest": fingerprint(part)})
        for name in ARMS:
            shift.check_control(block, name)
            for k in ("replies", "logp"):
                aggregate[name][k].extend(block[name][k])
        print(f"Verified {j + 1}/3", flush=True)
    data["arms"] = aggregate
    audit(data, host, sha)
    record_usage(out / "usage.json", start, cfg)
    publish(out / "run.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("verify")
    job = modes.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("edit", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--resume", action="store_true")
    review = modes.add_parser("audit")
    review.add_argument("host", choices=HOSTS)
    review.add_argument("--file", type=Path)
    review.add_argument("--primary", type=Path)
    for cmd in (job, review):
        cmd.add_argument("--sha256", default=PUBLIC)
    args = parser.parse_args()
    if args.action == "run":
        run(args.host, args.model, args.edit, args.out, args.sha256, args.resume)
    elif args.action == "verify":
        print(identity("gpu", PUBLIC)["questions"])
    else:
        f = read(args.file or shift.HERE / f"unknown-{args.host}.json")
        result = audit(
            f, args.host, args.sha256, read(args.primary) if args.primary else None
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
