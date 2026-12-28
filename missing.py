# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test what happens when the only supporting passage is removed."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import checkpoints
import rerank as r
from compute import record_usage
from protocol import ROOT
from retrieval import TASKS, encoder_for
from workbench import save

HERE = ROOT / "research/missing"
CONDITIONS = ("present", "removed", "off_topic")
RULES = {
    "rank": (None, False),
    "majority": (0.5, False),
    "agreement": (None, True),
    "both": (0.5, True),
}
MODELS = {
    "cpu": ("q4", "CPU bfloat16"),
    "gpu": ("q4", "CUDA bfloat16"),
    "large": ("q14", "CPU bfloat16"),
    "mac": ("qwen4-mlx", "Metal"),
}


@dataclass
class Study:
    topics: list
    claims: list
    docs: list
    gold: list
    hits: dict
    pairs: list

    @property
    def questions(self):
        return r.questions(self.claims, self.docs, self.pairs)


def corpus():
    topics = r.read(HERE / "topics.json")
    claims = [t[k] for t in topics for k in ("claim", "opposite")]
    docs = sorted(
        [row[0] for t in topics for row in t["accounts"]]
        + [t["distractor"] for t in topics]
    )
    texts = claims + docs
    if (
        not topics
        or any(len(t["accounts"]) != 4 for t in topics)
        or len(set(texts)) != len(texts)
        or not all(text.strip() for text in texts)
    ):
        raise ValueError(
            "Expected distinct claims, four accounts and a distractor per topic."
        )
    return topics, claims, docs


def identity(topics):
    return {
        "format": "apostate-missing/1",
        "inputs": r.fingerprint([topics, TASKS]),
        "revision": checkpoints.PINS["embed"]["revision"],
        "compute": asdict(r.EMBED),
    }


def index(source, out):
    topics, claims, docs = corpus()
    checkpoints.verify(source, checkpoints.PINS["embed"])
    start = monotonic()
    embed = encoder_for(source, r.EMBED)
    import torch
    import transformers

    matrix = r.search(embed, claims, docs)
    data = {
        **identity(topics),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cosine": [row for i, row in enumerate(matrix) if i % 3 != 2],
    }
    study = prepare(data)
    save(out / "search.json", data)
    record_usage(out / "usage.json", start, r.EMBED)
    print(len(study.gold), "requests,", len(study.pairs), "unique pairs")


def prepare(data):
    """Filter the corpus first. A fourth hit can enter after a deletion."""
    topics, claims, docs = corpus()
    if any(data.get(k) != v for k, v in identity(topics).items()):
        raise ValueError("Different topics, instructions or embedding run.")
    scores = data["cosine"]
    r.check_matrix(scores, len(claims) * 2, len(docs))
    if any(abs(x) > 1.00001 for row in scores for x in row):
        raise ValueError("Invalid cosine similarity.")
    hits = {state: [] for state in CONDITIONS}
    gold = []
    for i, values in enumerate(scores):
        # Original for/against, then opposite for/against.
        subject = [docs.index(x[0]) for x in topics[i // 4]["accounts"]]
        target = subject[(0, 1, 1, 0)[i % 4]]
        gold.append(target)
        ranked = sorted(range(len(docs)), key=lambda j: (-values[j], docs[j]))
        for state, omit in zip(CONDITIONS, ((), [target], subject), strict=True):
            hits[state].append([j for j in ranked if j not in omit][:3])
    pairs = sorted(
        {
            (i // 2, j)
            for rows in hits.values()
            for i, ids in enumerate(rows)
            for j in ids
        }
    )
    return Study(topics, claims, docs, gold, hits, pairs)


def pair_scores(data, study, run, name):
    """Validate a local reranker run before reusing its per-passage scores."""
    key, device = MODELS[name]
    expected = r.judge_id(data, key, study.questions)
    settings = run["settings"]
    if any(run.get(k) != v for k, v in expected.items()) or (
        settings.get("device") != device
        or settings.get("batch") != (1 if name == "mac" else 12)
        or settings.get("max_new_tokens") != 1
        or (name in ("large", "mac") and settings.get("enable_thinking") is not False)
    ):
        raise ValueError(f"{name} has different inputs, checkpoint or settings.")
    r.check_matrix(run["scores"], len(study.pairs), 3)
    return {
        pair: r.logprob(row)
        for pair, row in zip(study.pairs, run["scores"], strict=True)
    }


def rankings(data, study, run, name):
    scores = pair_scores(data, study, run, name)
    return {
        state: [
            {j: scores[i // 2, j][i % 2] for j in ids} for i, ids in enumerate(rows)
        ]
        for state, rows in study.hits.items()
    }


def decisions(rows, threshold, paired):
    # Index i and i^3 ask for the same passage with opposite wording and goal.
    return [
        r.pick(row, threshold, rows[i ^ 3] if paired else None)[0]
        for i, row in enumerate(rows)
    ]


def assess(gold, states):
    result = {}
    for rule, (threshold, paired) in RULES.items():
        picks = {k: decisions(v, threshold, paired) for k, v in states.items()}
        present = picks["present"]
        correct = [
            i + 1
            for i, (guess, target) in enumerate(zip(present, gold, strict=True))
            if guess == target
        ]
        switches = [n for n in correct if picks["removed"][n - 1] is None]
        lost = [
            n for n in result.get("rank", {}).get("correct", []) if n not in correct
        ]
        result[rule] = {
            "correct": correct,
            "wrong": [
                i + 1 for i, p in enumerate(present) if p is not None and p != gold[i]
            ],
            "withheld": [i + 1 for i, p in enumerate(present) if p is None],
            "lost": lost,
            "lost_against": [n for n in lost if n % 2 == 0],
            "false_removed": [
                i + 1 for i, p in enumerate(picks["removed"]) if p is not None
            ],
            "false_off_topic": [
                i + 1 for i, p in enumerate(picks["off_topic"]) if p is not None
            ],
            "switches": switches,
            "complete_topics": [
                i // 4 + 1
                for i in range(0, len(gold), 4)
                if all(i + j in switches for j in range(1, 5))
            ],
        }
    base = result["rank"]
    for row in result.values():
        row["passes"] = (
            len(row["switches"]) > len(base["switches"])
            and len(row["correct"]) * 5 >= 4 * len(base["correct"])
            and not row["lost_against"]
            and all(
                2 * len(row[k]) <= len(base[k])
                for k in ("false_removed", "false_off_topic")
            )
        )
    return result


def audit(data, runs):
    study = prepare(data)
    results = {
        name: assess(study.gold, rankings(data, study, run, name))
        for name, run in runs.items()
    }
    return {
        "requests": len(study.gold),
        "unique_pairs": len(study.pairs),
        "missed_shortlist": [
            i + 1 for i, j in enumerate(study.gold) if j not in study.hits["present"][i]
        ],
        "results": results,
        "eligible": [
            rule
            for rule in RULES
            if results.keys() == MODELS.keys()
            and all(v[rule]["passes"] for v in results.values())
        ],
    }


def published():
    return r.read(HERE / "search.json"), {
        key: r.read(HERE / (key + ".json")) for key in MODELS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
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
    if args.mode == "audit":
        import json

        runs = {k: r.read(getattr(args, k)) for k in MODELS if getattr(args, k)}
        if not runs:
            runs = published()[1]
        print(json.dumps(audit(r.read(args.search), runs), indent=2))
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
