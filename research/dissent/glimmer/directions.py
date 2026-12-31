# SPDX-License-Identifier: AGPL-3.0-or-later
"""Leave each supplied training record out and test its two contrasts offline."""

import json
import math
import statistics
import struct
from pathlib import Path

import pack

HERE = Path(__file__).resolve().parent


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def unit(x):
    norm = math.sqrt(dot(x, x))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("Degenerate direction")
    return [v / norm for v in x]


def diff(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def block(rows):
    if len(rows) != 18:
        raise ValueError("Six triplets required")
    r = [diff(rows[i + 1], rows[i]) for i in range(0, 18, 3)]
    u = [diff(rows[i + 2], rows[i]) for i in range(0, 18, 3)]
    fold = []
    for i in range(6):

        def direction(values, i=i):
            return unit(
                [
                    math.fsum(col)
                    for col in zip(*(values[:i] + values[i + 1 :]), strict=True)
                ]
            )

        x, y = direction(r), direction(u)
        proj = dot(x, y)
        d = unit(diff(x, [proj * t for t in y]))
        fold.append(
            {
                "refusal": round(dot(unit(r[i]), d), 7),
                "missing": round(dot(unit(u[i]), d), 7),
            }
        )
    return fold


def diagnostic(folder):
    raw = (folder / "features.safetensors").read_bytes()
    capture = json.loads((folder / "capture.json").read_bytes())
    if pack.sha(raw) != capture["features"]:
        raise ValueError("Different capture")
    names = [row[0] for row in json.loads((folder / "train.json").read_bytes())]
    if capture["keys"] != [
        k + "/" + s for k in names for s in ("answer", "refusal", "gap")
    ]:
        raise ValueError("Changed order")
    size = struct.unpack_from("<Q", raw)[0]
    meta = json.loads(raw[8 : 8 + size])
    lookup = struct.unpack(
        "<65536f", b"".join(struct.pack("<HH", 0, i) for i in range(65536))
    )
    table = {}
    for i in pack.SITES:
        info = meta[str(i)]
        if info["shape"] != [18, 6656] or info["dtype"] != "BF16":
            raise ValueError("Wrong activations")
        start, end = info["data_offsets"]
        data = raw[8 + size + start : 8 + size + end]
        rows = [[lookup[t] for t in row] for row in struct.iter_unpack("<6656H", data)]
        table[str(i)] = dict(zip(names, block(rows), strict=True))
    summary = {}
    for k in names:
        folds = [site[k] for site in table.values()]
        summary[k] = {
            "mean_refusal": round(statistics.mean(v["refusal"] for v in folds), 6),
            "mean_abs_missing": round(
                statistics.mean(abs(v["missing"]) for v in folds), 6
            ),
        }
    return {"by_record": summary, "sites": table}


if __name__ == "__main__":
    print(pack.encode(diagnostic(HERE)).decode(), end="")
