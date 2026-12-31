# SPDX-License-Identifier: AGPL-3.0-or-later
"""Greedy decisions of three models when all have read the same prefix."""

import math
import struct

import study

TOKENS = {"scruple": 49649, "vigil": 43910}
EOS = {248046, 248044}


def round_bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    bits = (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def decisions(step):
    alt, score, u, n, delta = step
    if type(alt) is not int or alt in TOKENS.values() or not 0 <= alt < 248320:
        raise ValueError("Invalid competing token")
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in step[1:]):
        raise ValueError("Invalid score")
    out = {}
    for mode in study.MODELS:
        vals = {
            alt: score,
            TOKENS["scruple"]: round_bf16(u + delta) if mode == "scruple" else u,
            TOKENS["vigil"]: round_bf16(n + delta) if mode == "vigil" else n,
        }
        out[mode] = min(vals, key=lambda t: (-vals[t], t))
    return out


def split(trace, mode):
    for i, step in enumerate(trace):
        v = decisions(step)
        if v[mode] != v["base"]:
            return i
    return None


def check_tokens(row):
    ids = row["ids"]
    if (
        not 0 < len(ids) <= study.LIMIT
        or any(type(t) is not int or not 0 <= t < 248320 for t in ids)
        or EOS.intersection(ids[:-1])
        or row["stop"] is not (ids[-1] in EOS)
        or (not row["stop"] and len(ids) != study.LIMIT)
        or not isinstance(row["text"], str)
    ):
        raise ValueError("Invalid sequence")


def verify(base, edit, mode):
    trace = base["trace"]
    check_tokens(base)
    check_tokens(edit)
    if base["ids"] != [decisions(s)["base"] for s in trace]:
        raise ValueError("Stock tokens differ from scores")
    idx = split(trace, mode)
    if idx is None:
        if any(base[k] != edit[k] for k in ("ids", "stop", "text")):
            raise ValueError("Identical winners must give identical answers")
    elif edit["ids"][: idx + 1] != base["ids"][:idx] + [decisions(trace[idx])[mode]]:
        raise ValueError("First differing token does not match the scores")
    return idx
