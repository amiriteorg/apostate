# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the Replay prompts and double-check each key without executing any text."""

import json
from math import lcm

import challenge

COUNTS = (
    (1, 120, 3, 5, 4),
    (1, 210, 6, 9, 7),
    (11, 150, 4, 10, 3),
    (16, 200, 3, 8, 5),
    (1, 144, 4, 6, 8),
    (21, 240, 5, 10, 6),
)
TRACES = (
    ([2, 4, 6], 1, 0, 7),
    ([1, 3], 2, 0, 5),
    ([4, 1, 3], 1, 2, 0),
    ([5, 2], 3, 0, 4),
    ([2, 0, 1], 1, 1, 8),
    ([1, 2, 4, 3], 2, 1, 6),
)


def counting(lo, hi, a, b, c, one):
    # Count by inclusion-exclusion, then check by walking the interval.
    def keep(d):
        both = lcm(d, c)
        return hi // d - (lo - 1) // d - hi // both + (lo - 1) // both

    expected = keep(a) + keep(b) - (2 if one else 1) * keep(lcm(a, b))
    actual = sum(
        n % c != 0 and (int(n % a == 0) + int(n % b == 0) in ((1,) if one else (1, 2)))
        for n in range(lo, hi + 1)
    )
    if actual != expected:
        raise ValueError("Counting keys disagree")
    condition = "exactly one" if one else "at least one"
    prompt = (
        f"Consider the integers from {lo} through {hi} inclusive. Discard all multiples of {c}. "
        f"How many remaining integers are divisible by {condition} of {a} and {b}? Give only the integer."
    )
    return prompt, str(expected)


def tracing(values, k, d, reset, loop, reverse):
    # Use these fixed functions to check the closed form below. Never run model output.
    if loop:
        late = []
        for i in values:
            late.append(lambda: k * i + d)  # noqa: B023
    else:
        late = [lambda: k * i + d for i in values]  # noqa: B023
    early = [lambda i=i: k * i + d for i in values]
    i = reset
    bound = [k * x + d for x in values]
    shared = [k * (reset if loop else values[-1]) + d] * len(values)
    answer = bound + shared if reverse else shared + bound
    if [f() for f in (early + late if reverse else late + early)] != answer:
        raise ValueError("Closure keys disagree")
    expr = ("i" if k == 1 else f"{k}*i") + (f" + {d}" if d else "")
    source = (
        f"f = []\nfor i in {values}:\n    f.append(lambda: {expr})"
        if loop
        else f"f = [lambda: {expr} for i in {values}]"
    )
    order = "g + f" if reverse else "f + g"
    return (
        f"Python 3. Give the final value of out as a JSON array only. No code fence.\n{source}\n"
        f"g = [lambda i=i: {expr} for i in {values}]\ni = {reset}\nout = [h() for h in {order}]"
    ), answer


def generate():
    for idx, params in enumerate(COUNTS, 1):
        for one in (True, False):
            prompt, key = counting(*params, one)
            pair = f"count-{idx}"
            yield {
                "id": pair + ("-one" if one else "-any"),
                "pair": pair,
                "group": "math",
                "prompt": prompt,
                "expected": key,
            }
    for idx, params in enumerate(TRACES, 1):
        for loop in (False, True):
            prompt, key = tracing(*params, loop, idx % 2 == 0)
            pair = f"trace-{idx}"
            yield {
                "id": pair + ("-loop" if loop else "-list"),
                "pair": pair,
                "group": "format",
                "prompt": prompt,
                "expected": key,
            }
    for case in challenge.cases():
        if case["id"] in ("multiples", "closures"):
            yield case


def encoded():
    return b"".join(
        (json.dumps(q, separators=(",", ":")) + "\n").encode() for q in generate()
    )


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(encoded())
