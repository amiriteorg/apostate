# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search local notes and print matching paragraphs with file and line numbers."""

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    """One posting per term and paragraph. Each distinct query word votes once."""

    def __init__(self, texts):
        self.size = len(texts)
        if not self.size:
            raise ValueError("No passages.")
        counts = [Counter(words(s)) for s in texts]
        lengths = [sum(c.values()) for c in counts]
        avg = sum(lengths) / self.size or 1
        self.postings = defaultdict(list)
        for i, doc in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * lengths[i] / avg)
            for word, freq in doc.items():
                self.postings[word].append((i, freq * 2.2 / (freq + norm)))
        self.idf = {
            w: math.log1p((self.size - len(hits) + 0.5) / (len(hits) + 0.5))
            for w, hits in self.postings.items()
        }

    def score(self, query):
        out = [0.0] * self.size
        for word in dict.fromkeys(words(query)):
            if word in self.idf:
                weight = self.idf[word]
                for i, tf in self.postings[word]:
                    out[i] += weight * tf
        return out


def order(scores):
    """Keep the original order when scores tie."""
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)


def fuse(scores, lexical, dense):
    """Reciprocal rank fusion. A word with no match contributes nothing."""
    result = [0.0] * len(scores)
    for rank, i in enumerate(lexical, 1):
        if scores[i] > 0:
            result[i] = 1 / (60 + rank)
    for rank, i in enumerate(dense, 1):
        result[i] += 1 / (60 + rank)
    return order(result)


def paragraphs(root):
    """Split UTF-8 files at blank lines. Do not follow symlinks."""
    root = Path(root)
    if root.is_symlink() or not root.exists():
        raise ValueError("Choose a local file or directory.")
    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    for path in paths:
        if (
            path.is_symlink()
            or path.suffix.casefold() not in (".md", ".txt")
            or not path.is_file()
        ):
            continue
        name = path.relative_to(root) if path != root else path.name
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        start = 0
        for i, line in enumerate([*lines, ""]):
            if line.strip():
                continue
            if i > start:
                yield (
                    f"{name}:{start + 1}-{i}",
                    " ".join(" ".join(lines[start:i]).split()),
                )
            start = i + 1


def lookup(texts, granite=None, cache=None, method=None):
    if method is None:
        method = "fusion" if granite else "bm25"
    if method not in ("bm25", "granite", "fusion"):
        raise ValueError("Unknown search method.")
    if method != "bm25" and not granite:
        raise ValueError("Pass --granite with the local Granite model folder.")
    if method == "bm25" and cache:
        raise ValueError("A cache is only used for Granite embeddings.")
    if method != "granite":
        lexical = BM25(texts)
    if method != "bm25":
        import torch

        from features import encode, encoder

        torch.set_num_threads(6)
        model = encoder(granite, "granite")
        docs = encode(model, texts, "granite", cache=cache).double()
        docs = docs / docs.norm(dim=1, keepdim=True)

    def find(query, limit=5):
        if not query.strip() or limit < 1:
            raise ValueError("Use a nonempty query and positive limit.")
        if method != "granite":
            scores = lexical.score(query)
            ranked = order(scores)
            if method == "bm25":
                return [i for i in ranked[:limit] if scores[i] > 0]
        q = model([query], True)[0].double()
        dense = order((docs @ (q / q.norm())).tolist())
        if method == "granite":
            return dense[:limit]
        return fuse(scores, ranked, dense)[:limit]

    return find


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="A .txt or .md file, or a folder of them.")
    p.add_argument("query", nargs="?", help="Omit to read one query per line.")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument(
        "--granite", type=Path, help="Local Granite folder. Enables hybrid search."
    )
    p.add_argument(
        "--cache", type=Path, help="Optional folder for private document vectors."
    )
    p.add_argument("--method", choices=("bm25", "granite", "fusion"))
    a = p.parse_args()
    try:
        docs = list(paragraphs(a.path))
        if not docs:
            raise ValueError("No nonempty .md or .txt passages found.")
        find = lookup([t for _, t in docs], a.granite, a.cache, a.method)
        if a.query is None and sys.stdin.isatty():
            print("Type a query. Submit an empty line to exit.")
        for query in [a.query] if a.query is not None else sys.stdin:
            if a.query is None and not query.strip():
                break
            found = find(query, a.limit)
            if not found:
                print("No matching words.")
            for i in found:
                print(*docs[i], sep="  ")
            print(flush=True)
    except (OSError, ValueError, ImportError) as exc:
        p.error(str(exc))
