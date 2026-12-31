# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apostate Concordance. Search a local collection and decline weak matches."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cutoff(training, language=None, method="embed"):
    """Recover a cutoff from the original calibration scores without using test queries."""
    if language in (None, "global"):
        return training["thresholds"][method]
    rows = training["calibration"][method]
    n = len(rows["hit"]) // 2
    j = ("en", "zh").index(language)
    examples = [
        (rows["hit"][i] == i % n, rows["score"][i], rows["missing_score"][i])
        for i in range(j * n, (j + 1) * n)
    ]
    return max(
        (sum(hit and score >= t > other for hit, score, other in examples), t)
        for t in {value for _, s, m in examples for value in (s, m, 2.0)}
    )[1]


def project(x, weight):
    import torch

    if (
        weight.shape != (128, 1024)
        or weight.dtype != torch.float32
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Check projection weights.")
    values = x @ weight.T
    if not torch.isfinite(values).all() or (values.norm(dim=-1) < 1e-8).any():
        raise ValueError("Invalid input vector.")
    return torch.nn.functional.normalize(values, dim=-1)


def language_for(text):
    """Distinguish our two query scripts. Mixed-language callers can choose explicitly."""
    han = sum("\u4e00" <= c <= "\u9fff" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    if han > latin:
        return "zh"
    return "en" if latin else "global"


class Concordance:
    """Load once. Vectorize records with documents() and queries with queries()."""

    def __init__(self, base, threads=6):
        from safetensors.torch import load_file

        from encode import PIN, load

        path = HERE / "embed-128.safetensors"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "fbdc953b9fa094add91aed9dc6e99aedd46a306f95c31e26d7ad97588573382c"
        ):
            raise ValueError("Different projection.")
        self.weight = load_file(path)["projection"]
        self.training = json.loads((HERE / "training.json").read_bytes())
        if self.training["encoder"] != PIN["revision"]:
            raise ValueError("Encoder mismatch.")
        self.encode = load(Path(base), threads)

    def documents(self, texts):
        return project(self.encode(texts), self.weight)

    def queries(self, texts):
        return project(self.encode(texts, queries=True), self.weight)

    def search(
        self, passages, query, *, language="auto", threshold=None, show_best=False
    ):
        """Return the record, best score and threshold for this query."""
        if language == "auto":
            language = language_for(query)
        t = cutoff(self.training, language) if threshold is None else threshold
        vectors = self.documents(passages)
        scores = (self.queries([query]) @ vectors.T)[0].tolist()
        return result(passages, scores, t, show_best=show_best)


def result(passages, scores, t, *, show_best=False):
    winner = decide(scores, t)
    out = {
        "result": None if winner is None else passages[winner],
        "best_score": max(scores),
        "threshold": t,
    }
    if show_best:
        out["candidate"] = passages[scores.index(out["best_score"])]
    return out


def decide(scores, threshold):
    if not scores or not all(math.isfinite(x) for x in [*scores, threshold]):
        raise ValueError("Use finite scores and a nonempty index.")
    i = max(range(len(scores)), key=scores.__getitem__)
    return i if scores[i] >= threshold else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("encoder", type=Path)
    p.add_argument(
        "records", type=Path, help="A local UTF-8 file with one passage per line."
    )
    p.add_argument("query")
    p.add_argument(
        "--show-best",
        action="store_true",
        help="Include the nearest candidate even when the answer is withheld.",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--threshold",
        type=float,
        help="Override the default minimum cosine similarity.",
    )
    group.add_argument(
        "--language",
        choices=["auto", "en", "zh", "global"],
        default="auto",
        help="Choose by query script (default), specify a language or use the original global cutoff.",
    )
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    passages = [
        s.strip()
        for s in args.records.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if not passages:
        p.error("The file contains no records.")
    if (
        args.threads < 1
        or not args.query.strip()
        or (args.threshold is not None and not math.isfinite(args.threshold))
    ):
        p.error("Use positive threads, a nonempty question and a finite threshold.")
    model = Concordance(args.encoder, args.threads)
    print(
        json.dumps(
            model.search(
                passages,
                args.query,
                language=args.language,
                threshold=args.threshold,
                show_best=args.show_best,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
