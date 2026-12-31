# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a rank-one Muse edit and its matched control using only Python's standard library."""

import math
import struct
import sys
from pathlib import Path

if not getattr(__loader__, "archive", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "glimmer"))
import pack

BASIS = ("olmo", "q8", "random")
FILES = {"edit": "iconoclast.gguf", "control": "control.gguf"}


def norm(v):
    return math.sqrt(math.fsum(x * x for x in v))


def floats(buf):
    return struct.unpack(f"<{len(buf) // 4}f", buf)


def f32(seq):
    return struct.pack(f"<{len(seq)}f", *seq)


def mix(x, y, r):
    return [(1 - r) * a + r * b for a, b in zip(x, y, strict=True)]


def combine(parts, share=0.5, strength=1.0):
    """Combine the two contrasts BEFORE the outer product. Match ||BA|| at every block."""
    if set(parts) != set(BASIS) or not (0 <= share <= 1 and 0 <= strength <= 1):
        raise ValueError("Check basis, Qwen share and strength")
    out = {m: {} for m in FILES}
    for i in pack.SITES:

        def read(name, key, i=i):
            return floats(parts[name][i, key])

        a, b = (mix(read("olmo", key), read("q8", key), share) for key in ("A", "B"))
        length = norm(b)
        if not math.isfinite(length) or length < 1e-8:
            raise ValueError("Degenerate direction")
        a = [x / length for x in a]
        b = [x / length for x in b]
        ra, rb = read("random", "A"), read("random", "B")
        target = norm(a) * norm(b)
        control = norm(ra) * norm(rb)
        if not (
            math.isfinite(target)
            and math.isfinite(control)
            and min(target, control) > 1e-8
        ):
            raise ValueError("Bad projection")
        for key, x, y, scale in (
            ("edit", a, b, strength),
            ("control", ra, rb, strength * target / control),
        ):
            out[key][i, "A"] = f32(x)
            out[key][i, "B"] = f32([q * scale for q in y])
    return out


def bundle(parts, source, mode):
    """Reuse the frozen Interdict writer, keeping tensor offsets unchanged."""
    files = pack.bundle(parts, source)
    raw = files.pop(pack.GGUF)
    field = pack.string("general.name")
    old = field + struct.pack("<I", 8) + pack.string("Interdict 30B")
    label = "Iconoclast30B" if mode == "edit" else "Random Ctrl82"
    new = field + struct.pack("<I", 8) + pack.string(label)
    if len(new) != len(old) or raw.count(old) != 1:
        raise ValueError("Unexpected GGUF header")
    files[FILES[mode]] = raw.replace(old, new, 1)
    return files
