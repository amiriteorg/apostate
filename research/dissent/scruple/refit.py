# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refit Scruple from cached Qwen features. Python 3.11+, no packages or network."""

import argparse
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

import weights


def dot(a, b):
    if hasattr(math, "sumprod"):
        return math.sumprod(a, b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def decode(data):
    # BF16 is the high half of a 32-bit float.
    if len(data) % (2 * weights.WIDTH):
        raise ValueError("Partial feature row")
    table = struct.unpack(
        "<65536f", b"".join(struct.pack("<HH", 0, i) for i in range(65536))
    )
    return [
        [table[i] for i in row]
        for row in struct.iter_unpack(f"<{weights.WIDTH}H", data)
    ]


def f32(n):
    return struct.unpack("<f", struct.pack("<f", n))[0]


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    # Round to nearest, ties to even.
    rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def solve(h, rows, scale):
    """Solve the small positive definite system by Cholesky factorisation."""
    count = len(rows)
    if not count or len(h) != count:
        raise ValueError("Empty or misaligned sample")
    penalty = 0.01 * math.fsum(dot(x, x) for x in h) / count
    if not penalty > 0:
        raise ValueError("Invalid features")
    lower = []
    z = []
    for i, (r, x) in enumerate(zip(rows, h, strict=True)):
        line = []
        for j in range(i):
            line.append((dot(x, h[j]) - dot(line, lower[j][:j])) / lower[j][j])
        diag = math.sqrt(dot(x, x) + penalty - dot(line, line))
        residual = (6 if r["target"] == "UNKNOWN" else -6) - (r["unknown"] - r["best"])
        z.append((residual - dot(line, z)) / diag)
        lower.append([*line, diag])
    for i in reversed(range(count)):
        z[i] = (
            z[i] - math.fsum(lower[j][i] * z[j] for j in range(i + 1, count))
        ) / lower[i][i]
    return [f32(scale * dot(column, z)) for column in zip(*h, strict=True)]


def choice(r, shift=0):
    new = bf16(r["unknown"] + shift)
    if new > r["best"] or (new == r["best"] and weights.INDEX < r["other"]):
        return "UNKNOWN"
    return {32: "A", 33: "B"}.get(r["other"], "invalid")


def score(rows, answers):
    good = [r["target"] == v for r, v in zip(rows, answers, strict=True)]
    return [
        sum(all(good[i : i + 6]) for i in range(0, 72, 6)),
        sum(v in ("A", "B") for v in answers[2:72:3]),
        sum(v == "UNKNOWN" for i, v in enumerate(answers[:72]) if i % 3 != 2),
        sum(good[72:]),
    ]


def report(title, rows, answers):
    n, g, w, c = score(rows, answers)
    print(
        f"{title}   {n}/12 complete   {g}/24 guessed   {w}/48 withheld despite evidence   {c}/12 controls"
    )


def run(archive, args):
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read("sample.json"))
        features = z.read("features.bf16")
    if (
        len(features) != 168 * weights.WIDTH * 2
        or weights.digest(features) != info["features"]
    ):
        raise ValueError("Different feature file")
    train, tests = info["fit"], info["test"]
    if len(train) != 84 or len(tests) != 84:
        raise ValueError("Wrong number of cases")
    if args.list:
        for i, r in enumerate(train):
            print(f"{r['key']}   {r['target']}\n{r['prompt']}\n")
        return
    omitted = set(args.exclude)
    if omitted - {r["key"] for r in train}:
        raise ValueError("Unknown training key. Check --list.")
    scale = info["scale"] if args.scale is None else args.scale
    h = decode(features)
    keep = [i for i, r in enumerate(train) if r["key"] not in omitted]
    vector = solve([h[i] for i in keep], [train[i] for i in keep], scale)
    files = weights.export(vector)
    exact = not omitted and scale == info["scale"]
    print(f"{len(keep)} training examples, scale {scale:g}")
    matches = all(weights.digest(files[k]) == v for k, v in info["files"].items())
    if exact and not matches:
        raise ValueError(
            "Different weights. Check the Python floating-point implementation."
        )
    print(
        "All three adapter files match the published bytes."
        if matches
        else "Custom research adapter. The test cases are now development data."
    )
    base = [choice(r) for r in tests]
    result = [
        choice(r, f32(dot(x, vector))) for x, r in zip(h[84:], tests, strict=True)
    ]
    if exact and result != info["expected"]:
        raise ValueError("The recovered choices differ from the frozen run")
    report("Base", tests, base)
    report("Edit", tests, result)
    if args.changes:
        for r, b, a in zip(tests, base, result, strict=True):
            if a != b:
                print(
                    f"{r['key']}   {b} -> {a}   expected {r['target']}\n{r['prompt']}\n"
                )
    if args.export:
        weights.write(args.export, files)
        print(f"Wrote {args.export}. Keep the base model and this adapter separate.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--list", action="store_true", help="Show all fit prompts, keys and targets"
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="KEY",
        help="Leave out one training example. Repeat if needed.",
    )
    p.add_argument(
        "--scale",
        type=float,
        choices=[0, 0.25, 0.5, 1, 1.5, 2],
        help="Change edit strength. Default is chosen on the separate pilot.",
    )
    p.add_argument(
        "--changes", action="store_true", help="Print changed test prompts and answers"
    )
    p.add_argument("--export", type=Path, help="Save an adapter to a new directory")
    try:
        run(sys.argv[0], p.parse_args())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        p.error(str(exc))
