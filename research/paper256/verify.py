# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount all published results and check artifact hashes using only Python."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
NAMES = {
    "full": "Full 768",
    "previous": "Paper-128",
    "prefix": "First 256",
    "centered": "Centered 256",
    "float": "Paper-256 float",
    "int8": "Paper-256 int8",
}


def require(ok, what):
    if not ok:
        raise ValueError("Check " + what)


def recount(rows):
    scores = {}
    for method in NAMES:
        values = [r["rank"][method] for r in rows]
        valid = [x for x in values if x is not None]
        scores[method] = {
            "top1": valid.count(1),
            "top5": len([r for r in valid if r < 6]),
            "top10": len([r for r in valid if r < 11]),
            "mrr": sum(1 / v for v in valid) / len(rows),
        }
    wins = {m: {r["row"] for r in rows if r["rank"][m] == 1} for m in NAMES}
    changes = {
        k: {
            "gains": sorted(wins["int8"] - wins[k]),
            "losses": sorted(wins[k] - wins["int8"]),
        }
        for k in ("previous", "centered", "float")
    }
    return {"size": len(rows), "scores": scores, "changes": changes}


def audit(report):
    author, keyword = (report["cases"][k] for k in ("author", "keywords"))
    short = [r for r in author if r["overlap"] == "none"]
    require((len(author), len(short), len(keyword)) == (246, 194, 128), "split lengths")
    require(sum(r["overlap"] == "missing" for r in author) == 2, "missing targets")
    require(
        [sum(r["group"] == g for r in author) for g in ("manual_acl", "manual_iclr")]
        == [155, 91],
        "author groups",
    )
    for group, rows, maxrank in (("author", author, 57423), ("keywords", keyword, 992)):
        require(
            [r["row"] for r in rows] == sorted({r["row"] for r in rows}),
            "unique source rows",
        )
        for r in rows:
            if group == "author":
                require(r["overlap"] in ("missing", "shared", "none"), "phrase status")
            require(set(r["rank"]) == set(r["first"]) == set(NAMES), "all methods")
            for m, rank in r["rank"].items():
                if r.get("overlap") == "missing":
                    require(rank is None, "absent source")
                else:
                    require(type(rank) is int and 1 <= rank <= maxrank, "source rank")
                require((r["first"][m] in r["targets"]) == (rank == 1), "first title")
        require(recount(rows) == report[group], group + " outcomes")
    require(recount(short) == report["no_phrase"], "phrase subset")
    a = report["author"]["scores"]
    expected = a["int8"]["top1"] > max(
        a["previous"]["top1"], a["centered"]["top1"]
    ) and a["int8"]["top10"] >= max(a["previous"]["top10"], a["centered"]["top10"])
    require(report["improved"] is expected, "decision")


def load(folder=HERE):
    needed = {
        "paper-256.safetensors",
        "titles.safetensors",
        "training.json",
        "titles.jsonl",
        "results.json",
    }
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(name in needed, "artifact list")
        require(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name
        )
        needed.remove(name)
    require(not needed, "incomplete manifest")
    training = json.loads((folder / "training.json").read_bytes())
    require(
        [training[k] for k in ("fit", "development", "refit")] == [4344, 444, 4788],
        "training split",
    )
    require(
        len(training["candidates"]) == 11
        and training["selected"] == max(training["candidates"], key=lambda r: r["mrr"]),
        "validation choice",
    )
    report = json.loads((folder / "results.json").read_bytes())
    audit(report)
    return report


if __name__ == "__main__":
    data = load()
    for key in ("author", "no_phrase", "keywords"):
        print(key, data[key]["size"], "searches", data[key]["scores"]["int8"])
    print("Met the registered improvement rule", data["improved"])
