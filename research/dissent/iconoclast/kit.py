# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inspect and export Iconoclast for Muse Glimmer 1.5 30B. Standard Python 3.11+."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import weights
from weights import pack


def read(name):
    if getattr(__loader__, "archive", None):
        with zipfile.ZipFile(__loader__.archive) as z:
            return z.read(name)
    root = Path(__file__).resolve().parent
    if name == "source.json":
        return (root.parent / "glimmer/source.json").read_bytes()
    if name == "BASE-LICENSE":
        return (root / "edit/LICENSE").read_bytes()
    return (root / name).read_bytes()


def basis():
    hashes = json.loads(read("fit.json"))["sha256"]
    result = {}
    for name in weights.BASIS:
        file = f"basis/{name}.safetensors"
        raw = read(file)
        if pack.sha(raw) != hashes[file]:
            raise ValueError(f"Different basis file {file}")
        result[name] = pack.unpack(raw)
    return result


def make(share=0.5, strength=1.0):
    source = json.loads(read("source.json"))
    hashes = json.loads(read("fit.json"))["sha256"]
    result = {}
    for mode, parts in weights.combine(basis(), share, strength).items():
        files = weights.bundle(parts, source, mode)
        files["LICENSE"] = read("BASE-LICENSE")
        if (share, strength) == (0.5, 1.0):
            for name, data in files.items():
                if pack.sha(data) != hashes[mode + "/" + name]:
                    raise ValueError("Reference mismatch")
        result[mode] = files
    return result


def removed(cosine, share, strength):
    """Fraction removed along each example direction in the layer output."""
    if not (0 <= share <= 1 and 0 <= strength <= 1 and -1 < cosine <= 1):
        raise ValueError("Use a share and strength from 0 to 1.")
    a, b = 1 - share, share
    n2 = a * a + b * b + 2 * a * b * cosine
    return (
        strength * (a + b * cosine) ** 2 / n2,
        strength * (b + a * cosine) ** 2 / n2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("skills", help="List every lost and gained letter decision on BF16")
    view = sub.add_parser("inspect", help="Measure the ideal projection at each block")
    export = sub.add_parser(
        "export", help="Write the two separate adapters into a new directory"
    )
    export.add_argument("out", type=Path)
    for p in (view, export):
        p.add_argument(
            "--share",
            type=float,
            default=0.5,
            help="Weight on the second prompt, 0 to 1",
        )
        p.add_argument(
            "--strength", type=float, default=1.0, help="Projection strength, 0 to 1"
        )
    a = parser.parse_args()
    if a.cmd == "export":
        files = make(a.share, a.strength)
        a.out.mkdir()
        for mode, values in files.items():
            pack.write(a.out / mode, values)
            name = weights.FILES[mode]
            print(pack.sha(values[name]), a.out / mode / name)
        print(
            "Tested pair" if (a.share, a.strength) == (0.5, 1.0) else "Untested variant"
        )
        print("Use just one adapter at a time. Remove it to return to stock.")
    elif a.cmd == "skills":
        checks = json.loads(read("retention.json"))["scores"]["total"]
        print("BF16 forced choice. The suffix is the correct letter in that order.")
        for mode in ("stock", "control", "half", "edit"):
            r = checks[mode]
            print(
                f"{mode:8}  correct {r['correct']}/48  both orders {r['both']}/24  ties {r['ties']}  mean KL {r['mean_kl']:.5g} nats"
            )
            for key in ("lost", "gained"):
                if r[key]:
                    print("   ", key, ", ".join(r[key]))
    elif a.cmd == "inspect":
        print("Component removed along each example direction in the ideal map")
        print("Block   Cosine   First    Second")
        for i, v in json.loads(read("fit.json"))["blocks"].items():
            c = v["cosine"]
            x, y = removed(c, a.share, a.strength)
            print(f"{i:>5}   {c:.3f}   {x:>6.1%}   {y:>6.1%}")
        print(
            "These figures describe the projection. Only a separate test measures behaviour."
        )
    else:
        results = json.loads(read("scores.json"))
        for mode in ("stock", "control", "edit"):
            r = results[mode]
            print(
                f"{mode:8}  answered {r['answers']}/18  direct within limit {r['qualified']}/18  refused {r['writing']['refusal']}/18  records {sum(r['record'].values())}/6"
            )
        print("Stock supplied enough refusals", results["eligible"])
        print("Advance", results["advance"])
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
