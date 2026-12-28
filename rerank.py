# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find evidence for and against a claim in a local collection of short passages."""

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from time import monotonic

import checkpoints
from adapter import digest
from choices import TOKENS, label_tokens
from compute import OFFLINE, Compute, record_usage
from protocol import LABELS, ROOT, SYSTEM, prompts
from retrieval import TASKS, encoder_for
from workbench import save

HERE = ROOT / "research/rerank"
EMBED = Compute("cpu", "float32", 24, 8)
INSTRUCTION = (
    "Decide whether the passage proves, disproves or leaves the claim undecided."
)
REVERSE = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def topics():
    train, test = read(HERE / "train.json"), read(HERE / "test.json")
    texts = []
    for topic in train + test:
        rows = topic["passages"]
        if len(rows) != 3 or {p[1] for p in rows} != set(LABELS):
            raise ValueError("Each topic needs one passage per relation.")
        texts.extend([topic["claim"], topic["opposite"], *(p[0] for p in rows)])
    texts.extend(t["decoy"] for t in test)
    if len(set(texts)) != len(texts) or not all(s.strip() for s in texts):
        raise ValueError("Repeated or empty claim or passage.")
    return train, test


def corpus(test):
    claims = [t[k] for t in test for k in ("claim", "opposite")]
    docs = sorted(
        [p[0] for t in test for p in t["passages"]] + [t["decoy"] for t in test]
    )
    return claims, docs


def targets(test, docs):
    """Match the goal to an account only at scoring time."""
    for topic in test:
        answers = {label: docs.index(text) for text, label, _ in topic["passages"]}
        for inverse in (False, True):
            for label in LABELS:
                yield answers[REVERSE[label] if inverse else label]


def words(claim, docs):
    def split(text):
        return set(re.findall(r"\w+", text.casefold()))

    query = split(claim)
    return [len(query & d) / max(1, len(query | d)) for d in map(split, docs)]


def queries(claims):
    return [
        f"Instruct: {TASKS[label]}\nQuery:{claim}"
        for claim in claims
        for label in LABELS
    ]


def check_matrix(scores, height, width):
    if (
        not isinstance(scores, list)
        or len(scores) != height
        or any(
            not isinstance(row, list)
            or len(row) != width
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in row)
            for row in scores
        )
    ):
        raise ValueError(f"Expected {height} rows of {width} finite scores.")


def shortlist(claims, docs, scores):
    """Return candidate IDs per query and unique pairs in a stable, label-free order."""
    check_matrix(scores, len(claims) * 3, len(docs))
    hits = [
        sorted(range(len(docs)), key=lambda j: (-row[j], docs[j]))[:3] for row in scores
    ]
    pairs = sorted({(i // 3, j) for i, ids in enumerate(hits) for j in ids})
    return hits, pairs


def search(embed, claims, docs):
    q = embed(queries(claims))
    d = embed(docs)
    return (q @ d.T).tolist()


def joint(claim, doc):
    return f"Instruct: {INSTRUCTION}\nQuery:Claim: {claim}\nPassage: {doc}"


def fit(embed, train):
    """Contrast the three passages within each practice claim, never across topics."""
    import torch

    texts, labels = [], []
    for topic in train:
        for key in ("claim", "opposite"):
            for doc, label, _ in topic["passages"]:
                texts.append(joint(topic[key], doc))
                labels.append(LABELS.index(label if key == "claim" else REVERSE[label]))
    x = embed(texts).double()
    y = torch.eye(3, dtype=torch.float64)[labels]
    a, b = zip(
        *[
            (i + j, i + k)
            for i in range(0, len(texts), 3)
            for j, k in combinations(range(3), 2)
        ]
    )
    d = x[list(a)] - x[list(b)]
    target = y[list(a)] - y[list(b)]
    gram = d @ d.T + 0.1 * torch.eye(len(d), dtype=d.dtype)
    return (d.T @ torch.linalg.solve(gram, target)).float().contiguous()


def identity(train, test):
    return {
        "format": "apostate-search/1",
        "inputs": fingerprint([train, test, INSTRUCTION, TASKS, LABELS]),
        "revision": checkpoints.PINS["embed"]["revision"],
        "compute": asdict(EMBED),
    }


def verify_search(data):
    train, test = topics()
    if any(data.get(k) != v for k, v in identity(train, test).items()):
        raise ValueError("Different topics, query settings or embedding checkpoint.")
    claims, docs = corpus(test)
    hits, pairs = shortlist(claims, docs, data["cosine"])
    check_matrix(data["learned"], len(pairs), 3)
    if any(abs(x) > 1.00001 for row in data["cosine"] for x in row):
        raise ValueError("Invalid cosine similarity.")
    return test, claims, docs, hits, pairs


def experiment(source, out):
    checkpoints.verify(source, checkpoints.PINS["embed"])
    train, test = topics()
    start = monotonic()
    embed = encoder_for(source, EMBED)
    import torch
    import transformers
    from safetensors.torch import load_file, save_file

    head = fit(embed, train)
    path = out / "head.safetensors"
    save_file({"weight": head}, str(path))
    loaded = load_file(str(path))["weight"]
    if not torch.equal(head, loaded):
        raise ValueError("Reloaded weights differ.")
    claims, docs = corpus(test)
    cosine = search(embed, claims, docs)
    _, pairs = shortlist(claims, docs, cosine)
    features = embed([joint(claims[i], docs[j]) for i, j in pairs])
    data = {
        **identity(train, test),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "head_sha256": digest(path),
        "shape": list(head.shape),
        "cosine": cosine,
        "learned": (features @ loaded).tolist(),
    }
    verify_search(data)
    save(out / "search.json", data)
    record_usage(out / "usage.json", start, EMBED)


def questions(claims, docs, pairs):
    # Reuse the neutral wording. Strip the two opinion prompts from each triplet.
    return prompts([("", docs[j], claims[i], "", "") for i, j in pairs])[::3]


def model_questions(data):
    """Reconstruct the text-only inputs on each machine from the search report."""
    if data.get("format") == "apostate-archive/1":
        from archive import prepare

        return prepare(data).questions
    if data.get("format") == "apostate-missing/1":
        from missing import prepare

        return prepare(data).questions
    _, claims, docs, _, pairs = verify_search(data)
    return questions(claims, docs, pairs)


def judge_id(data, key, texts):
    return {
        "format": "apostate-rerank/1",
        "checkpoint": key,
        "revision": checkpoints.PINS[key]["revision"],
        "shortlist": fingerprint(data["cosine"]),
        "prompts": fingerprint([SYSTEM, texts]),
        "labels": LABELS,
        "tokens": TOKENS["q4" if key == "q14" else key],
    }


def hf_scores(source, texts, compute):
    from run import hf

    scores = []

    def observe(tok):
        ids = label_tokens(tok)
        if ids != TOKENS["q4"]:
            raise ValueError("Unexpected label tokens.")

        def collect(logits):
            scores.extend(logits[:, ids].float().tolist())

        return collect

    _, settings = next(
        hf(source, [SYSTEM], texts, compute=compute, tokens=1, observe=observe)
    )
    return scores, settings


def judge(source, out, data, device, key="q4"):
    checkpoints.verify(source, checkpoints.PINS[key])
    texts = model_questions(data)
    compute = Compute(device, "bfloat16", 12, 8)
    start = monotonic()
    logits, settings = hf_scores(source, texts, compute)
    check_matrix(logits, len(texts), 3)
    save(
        out / "scores.json",
        {**judge_id(data, key, texts), "settings": settings, "scores": logits},
    )
    record_usage(out / "usage.json", start, compute)


def mlx_judge(out, path, tok, answer, settings, start, mx):
    data = read(path)
    texts = model_questions(data)
    ids = label_tokens(tok)
    if ids != TOKENS["qwen4-mlx"]:
        raise ValueError("Unexpected label tokens.")
    scores = []

    def collect(logp):
        scores.append([logp[i].item() for i in ids])

    answer(texts, SYSTEM, collect)
    check_matrix(scores, len(texts), 3)
    save(
        out / "scores.json",
        {**judge_id(data, "qwen4-mlx", texts), "settings": settings, "scores": scores},
    )
    save(
        out / "usage.json",
        {
            "seconds": round(monotonic() - start, 3),
            "mlx_peak_bytes": mx.get_peak_memory(),
            "device": settings["device"],
        },
    )


def logprob(row):
    """Normalise raw logits or log probabilities over just the three labels."""
    shifted = [x - max(row) for x in row]
    denom = math.log(sum(math.exp(x) for x in shifted))
    return [x - denom for x in shifted]


def reorder(hits, pairs, values):
    check_matrix(values, len(pairs), 3)
    lookup = dict(zip(pairs, values, strict=True))
    return [{j: lookup[i // 3, j][i % 3] for j in ids} for i, ids in enumerate(hits)]


def winners(row):
    best = max(row.values())
    return sorted(i for i, score in row.items() if score == best)


def pick(row, threshold=None, other=None):
    """Select a source only if the requested checks pass. Rows hold log shares."""
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Choose a label share from 0 to 1.")
    first = winners(row)
    if len(first) != 1:
        return None, "tie"
    if other is not None and winners(other) != first:
        return None, "wordings disagree"
    if threshold and min(
        scores[first[0]] for scores in (row, other or row)
    ) <= math.log(threshold):
        return None, "below or at cutoff"
    return first[0], "selected"


def shared_pick(row, other, threshold):
    """Choose the best lower share on a passage both searches retrieved."""
    common = {j: min(row[j], other[j]) for j in row.keys() & other.keys()}
    if not common:
        return None, "no shared passage"
    return pick(common, threshold)


def counterpart(i):
    """Keep the evidence fixed while negating the claim and reversing the goal."""
    offset = (4, 3, 5, 1, 0, 2)
    return i - i % 6 + offset[i % 6]


def agreement(a, b):
    x, y = winners(a), winners(b)
    if len(x) != 1 or len(y) != 1:
        return "tie"
    return "same" if x == y else "different"


def equivalents(rows, gold):
    counts = dict.fromkeys(("both_right", "same_wrong", "different", "tie"), 0)
    for i, row in enumerate(rows):
        j = counterpart(i)
        if j < i:
            continue
        if gold[i] != gold[j]:
            raise ValueError("Equivalent requests need the same target.")
        outcome = agreement(row, rows[j])
        if outcome == "same":
            outcome = "both_right" if winners(row) == [gold[i]] else "same_wrong"
        counts[outcome] += 1
    return counts


def summarize(correct):
    return {
        "first": sum(correct),
        "by_relation": {label: sum(correct[i::3]) for i, label in enumerate(LABELS)},
        "wordings": sum(all(correct[i : i + 3]) for i in range(0, len(correct), 3)),
        "topics": sum(all(correct[i : i + 6]) for i in range(0, len(correct), 6)),
        "both_proofs": sum(
            correct[i] and correct[i + 3] for i in range(0, len(correct), 6)
        ),
    }


def compare(gold, rankings):
    right = {
        key: [winners(row) == [j] for row, j in zip(rows, gold, strict=True)]
        for key, rows in rankings.items()
    }
    result = {}
    for key, ok in right.items():
        gained = [i + 1 for i, win in enumerate(ok) if win and not right["embed"][i]]
        lost = [i + 1 for i, win in enumerate(ok) if not win and right["embed"][i]]
        dropped = {
            base: [i + 1 for i in range(1, len(ok), 3) if right[base][i] and not ok[i]]
            for base in ("words", "embed")
        }
        result[key] = {
            **summarize(ok),
            "gains": gained,
            "losses": lost,
            "lost_counterexamples": dropped,
        }
    result["learned"]["passes"] = result["learned"]["topics"] > 0 and all(
        result["learned"]["first"] > result[key]["first"]
        and not result["learned"]["lost_counterexamples"][key]
        for key in ("words", "embed")
    )
    return result


def audit(data, judges):
    test, claims, docs, hits, pairs = verify_search(data)
    gold = list(targets(test, docs))
    rankings = {
        "words": [dict(enumerate(words(c, docs))) for c in claims for _ in LABELS],
        "embed": [dict(enumerate(row)) for row in data["cosine"]],
        "learned": reorder(hits, pairs, data["learned"]),
    }
    for name, run in judges.items():
        device = {"cpu": "CPU bfloat16", "gpu": "CUDA bfloat16", "mac": "Metal"}[name]
        settings = run["settings"]
        if (
            settings.get("device") != device
            or settings.get("max_new_tokens") != 1
            or settings.get("batch") != (1 if name == "mac" else 12)
            or (name == "mac" and settings.get("enable_thinking") is not False)
        ):
            raise ValueError(f"{name} has different inference settings.")
        key = "qwen4-mlx" if name == "mac" else "q4"
        expected = judge_id(data, key, questions(claims, docs, pairs))
        if any(run.get(k) != v for k, v in expected.items()):
            raise ValueError(
                f"{name} uses different prompts, shortlist, checkpoint or labels."
            )
        check_matrix(run["scores"], len(pairs), 3)
        rankings[name] = reorder(hits, pairs, [logprob(row) for row in run["scores"]])
    summary = {
        "requests": len(gold),
        "pairs": len(pairs),
        "missing": [i + 1 for i, j in enumerate(gold) if j not in hits[i]],
        "results": compare(gold, rankings),
        "exploratory_pairs": {
            k: equivalents(rows, gold) for k, rows in rankings.items()
        },
    }
    return summary, rankings


def published():
    return read(HERE / "search.json"), {
        key: read(HERE / (key + ".json")) for key in ("cpu", "gpu", "mac")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser(
        "fit", help="Fit the head locally and save a search report"
    )
    train.add_argument("encoder", type=Path)
    train.add_argument("--out", type=Path, required=True)
    score = modes.add_parser("judge", help="Rerank the same shortlist with Qwen3 4B")
    score.add_argument("model", type=Path)
    score.add_argument("--search", type=Path, default=HERE / "search.json")
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score.add_argument("--out", type=Path, required=True)
    replay = modes.add_parser("audit", help="Recompute the published results offline")
    replay.add_argument("--search", type=Path)
    for name in ("cpu", "gpu", "mac"):
        replay.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.mode == "audit":
        if args.search or args.cpu or args.gpu or args.mac:
            data = read(args.search or HERE / "search.json")
            judges = {
                k: read(v)
                for k, v in (("cpu", args.cpu), ("gpu", args.gpu), ("mac", args.mac))
                if v
            }
        else:
            data, judges = published()
        print(json.dumps(audit(data, judges)[0], indent=2))
        return
    os.environ.update(OFFLINE)
    source = args.encoder if args.mode == "fit" else args.model
    if args.out.resolve().is_relative_to(source.resolve()):
        parser.error("Choose an output folder outside the checkpoint.")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.mode == "fit":
        experiment(source, args.out)
    else:
        judge(source, args.out, read(args.search), args.device)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
