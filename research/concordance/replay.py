# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the complete saved encoder on all test questions without the training caches."""

import argparse
from pathlib import Path

from search import Encoder, rankings, read
from second import audit, cohorts, summary
from study import verify


def replay(model, threads):
    original = verify()
    extra = audit()
    encoder = Encoder(model, threads)
    groups = list(cohorts())
    bundled, rule = read(model / "index.safetensors", groups[0][1], encoder.id)
    if rule != original["summary"]["trained"]["rule"]:
        raise ValueError("Different cutoff in the released index.")
    vectors = encoder.encode(groups[1][1])
    delta = (bundled - vectors[: len(bundled)]).abs().max().item()
    if delta > 1e-5:
        raise ValueError("Document index disagrees with the downloaded model.")
    print("Maximum note vector difference", delta, flush=True)
    for name, (_, docs, qs) in zip(("first", "second"), groups, strict=True):
        queries = encoder.encode([q["query"] for q in qs], queries=True)
        reference = (
            original["runs"]["trained"]["test"]
            if name == "first"
            else extra["runs"]["trained"]
        )
        new = rankings(queries, vectors[: len(docs)])
        if any(a[0][0] != b[0][0] for a, b in zip(reference, new, strict=True)):
            raise ValueError("First-ranked document changed.")
        diff = max(abs(a[0][1] - b[0][1]) for a, b in zip(reference, new, strict=True))
        if diff > 1e-5:
            raise ValueError("Top score changed.")
        reference[:] = new
        print(
            name, len(qs), "questions. Maximum top score difference", diff, flush=True
        )
    result = summary(original, extra)
    if result != extra["summary"]:
        raise ValueError("Scores differ from the saved evaluation.")
    print("Reproduced both tests with the downloaded model.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args()
    replay(a.model, a.threads)
