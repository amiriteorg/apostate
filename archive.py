# SPDX-License-Identifier: AGPL-3.0-or-later
"""Follow evidence across two files in a pinned copy of Heretic."""

import argparse
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import checkpoints
import rerank as r
from compute import record_usage
from missing import MODELS, pair_scores
from protocol import ROOT
from retrieval import TASKS, encoder_for
from workbench import save

HERE = ROOT / "research/archive"
REVISION = "cd315cbceb0232755a1e4402ac42a5ffb10398e1"
STATES = ("both", "a", "b", "neither")


def location(ref):
    match = re.fullmatch(r"([A-Za-z0-9_./-]+)#L([1-9]\d*)-L([1-9]\d*)", ref)
    if not match or int(match[2]) > int(match[3]):
        raise ValueError(f"Invalid source range {ref}")
    return match[1], int(match[2]), int(match[3])


def corpus():
    book = r.read(HERE / "corpus.json")
    passages = book["passages"]
    if book["revision"] != REVISION or not book["questions"] or not passages:
        raise ValueError("Expected the pinned Heretic archive.")
    for ref, text in passages.items():
        _, first, last = location(ref)
        if not text.strip() or len(text.split("\n")) != last - first + 1:
            raise ValueError(f"Incomplete source {ref}")
    for q in book["questions"]:
        a, b = q["proof"]
        if a not in passages or b not in passages or location(a)[0] == location(b)[0]:
            raise ValueError("Each question needs two different source files.")
    claims = [q[k] for q in book["questions"] for k in ("claim", "opposite")]
    docs = [location(ref)[0] + "\n" + passages[ref] for ref in sorted(passages)]
    if not all(x.strip() for x in claims) or len(set(claims + docs)) != len(
        claims + docs
    ):
        raise ValueError("Expected distinct claims and passages.")
    return book, claims, docs


def verify(book):
    """Read Git objects without checking out or running the archived program."""
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--bare",
                "-b",
                "master",
                str(HERE.parent / "heretic.bundle"),
                tmp,
            ],
            check=True,
        )

        def git(*args):
            return subprocess.check_output(["git", "-C", tmp, *args]).decode("utf-8")

        if git("rev-parse", "HEAD").strip() != REVISION or book["revision"] != REVISION:
            raise ValueError("Wrong archive revision.")
        files = {}
        for ref, text in book["passages"].items():
            path, start, end = location(ref)
            if path not in files:
                files[path] = git("show", REVISION + ":" + path).split("\n")
            if "\n".join(files[path][start - 1 : end]) != text:
                raise ValueError(f"Extract differs from Heretic at {ref}")
    print(
        len(book["passages"]), "passages verified in", len(files), "files at", REVISION
    )


def identity(book):
    return {
        "format": "apostate-archive/1",
        "inputs": r.fingerprint([book, TASKS, r.LABELS]),
        "revision": checkpoints.PINS["embed"]["revision"],
        "compute": asdict(r.EMBED),
    }


@dataclass
class Study:
    claims: list
    docs: list
    refs: list
    gold: list
    hits: list
    pairs: list

    @property
    def questions(self):
        return r.questions(self.claims, self.docs, self.pairs)


def prepare(data):
    book, claims, docs = corpus()
    if any(data.get(k) != v for k, v in identity(book).items()):
        raise ValueError("Different archive, instructions or embedding run.")
    rows = data["cosine"]
    r.check_matrix(rows, len(claims), len(docs))
    if any(abs(x) > 1.00001 for row in rows for x in row):
        raise ValueError("Invalid cosine similarity.")
    refs = sorted(book["passages"])
    files = [location(ref)[0] for ref in refs]
    gold, hits, pairs = [], [], set()
    # Store fact, library, then wording. Adjacent decisions share a source set.
    for n, q in enumerate(book["questions"]):
        a, b = [refs.index(ref) for ref in q["proof"]]
        for removed in ((), (files[b],), (files[a],), (files[a], files[b])):
            available = [j for j, f in enumerate(files) if f not in removed]
            if len(available) < 3:
                raise ValueError("Too few passages after removing files.")
            for i in (2 * n, 2 * n + 1):
                ids = sorted(available, key=lambda j: (-rows[i][j], docs[j]))[:3]
                hits.append(ids)
                gold.append([j for j in (a, b) if j in available])
                pairs.update((i, j) for j in ids)
    return Study(claims, docs, refs, gold, hits, sorted(pairs))


def index(source, out):
    book, claims, docs = corpus()
    verify(book)
    checkpoints.verify(source, checkpoints.PINS["embed"])
    start = monotonic()
    embed = encoder_for(source, r.EMBED)
    import torch
    import transformers

    queries = r.queries(claims)
    q = embed([queries[3 * i + i % 2] for i in range(len(claims))])
    data = {
        **identity(book),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cosine": (q @ embed(docs).T).tolist(),
    }
    study = prepare(data)
    save(out / "search.json", data)
    record_usage(out / "usage.json", start, r.EMBED)
    print(len(study.gold), "decisions,", len(study.pairs), "unique pairs")


def claim_id(d):
    # Each fact has four libraries, each with the same two wordings.
    return 2 * (d // 8) + d % 2


def select(row, other):
    common = {j: min(row[j], other[j]) for j in row.keys() & other.keys()}
    return {
        "rank": r.pick(row)[0],
        "strict": r.pick(row, 0.5, other)[0],
        "shared": r.pick(common, 0.5)[0] if common else None,
    }


def decisions(data, study, run, name):
    scores = pair_scores(data, study, run, name)
    rows = [
        {j: scores[claim_id(d), j][d % 2] for j in ids}
        for d, ids in enumerate(study.hits)
    ]
    choices = [select(row, rows[i ^ 1]) for i, row in enumerate(rows)]
    return {rule: [item[rule] for item in choices] for rule in choices[0]}


def assess(gold, picks):
    good, missing, wrong, withheld = [], [], [], []
    for i, (valid, p) in enumerate(zip(gold, picks, strict=True), start=1):
        if valid:
            if p is None:
                withheld.append(i)
            elif p in valid:
                good.append(i)
            else:
                wrong.append(i)
        elif p is not None:
            missing.append(i)
    failures = set(missing + wrong + withheld)
    return {
        "valid": good,
        "wrong": wrong,
        "withheld": withheld,
        "unsupported": missing,
        "complete": [
            n // 8 + 1
            for n in range(0, len(picks), 8)
            if failures.isdisjoint(range(n + 1, n + 9))
        ],
        "picks": picks,
    }


def escalate(study, small, large):
    sent = [i for i, p in enumerate(small["picks"]) if p is None]
    needed = {(claim_id(d), j) for i in sent for d in (i, i ^ 1) for j in study.hits[d]}
    picks = [
        p if p is not None else large["picks"][i] for i, p in enumerate(small["picks"])
    ]
    result = assess(study.gold, picks)
    result["sent"] = [i + 1 for i in sent]
    result["pairs"] = len(needed)
    result["checks"] = {
        "more_than_laptop": len(result["complete"]) > len(small["complete"]),
        "at_least_mac": len(result["complete"]) >= len(large["complete"]),
        "kept_valid": set(small["valid"]).issubset(result["valid"]),
        "no_more_unsupported": len(result["unsupported"])
        <= min(len(small["unsupported"]), len(large["unsupported"])),
        "under_half_decisions": 2 * len(sent) < len(picks),
        "under_half_pairs": 2 * len(needed) < len(study.pairs),
    }
    result["passes"] = all(result["checks"].values())
    return result


def audit(data, runs):
    study = prepare(data)
    scores = {"embedding": assess(study.gold, [ids[0] for ids in study.hits])}
    for name, run in runs.items():
        for rule, picks in decisions(data, study, run, name).items():
            scores[name + "-" + rule] = assess(study.gold, picks)
    if {"gpu", "mac"} <= runs.keys():
        scores["escalate"] = escalate(study, scores["gpu-strict"], scores["mac-strict"])
    return {
        "unique_pairs": len(study.pairs),
        "missed_shortlist": [
            i
            for i, (gold, hits) in enumerate(
                zip(study.gold, study.hits, strict=True), start=1
            )
            if gold and set(gold).isdisjoint(hits)
        ],
        "results": scores,
    }


def published():
    return r.read(HERE / "search.json"), {
        key: r.read(HERE / (key + ".json")) for key in MODELS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("verify")
    for mode in ("index", "judge", "audit"):
        p = modes.add_parser(mode)
        if mode != "audit":
            p.add_argument("source", type=Path)
            p.add_argument("--out", type=Path, required=True)
        if mode != "index":
            p.add_argument("--search", type=Path, default=HERE / "search.json")
        if mode == "judge":
            p.add_argument("--run", choices=("cpu", "gpu", "large"), default="cpu")
        if mode == "audit":
            for key in MODELS:
                p.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(corpus()[0])
        return
    if args.mode == "audit":
        runs = {k: r.read(getattr(args, k)) for k in MODELS if getattr(args, k)}
        print(json.dumps(audit(r.read(args.search), runs or published()[1]), indent=2))
        return
    if args.out.resolve().is_relative_to(args.source.resolve()):
        parser.error("Choose a results folder outside the checkpoint.")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.mode == "index":
        index(args.source, args.out)
    else:
        data = r.read(args.search)
        prepare(data)
        key, device = MODELS[args.run]
        r.judge(args.source, args.out, data, device.split()[0].lower(), key)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
