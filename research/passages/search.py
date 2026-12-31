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

    def score(self, query, ids=None):
        """Restrict the candidates but retain corpus-wide BM25 weights."""
        positions = None if ids is None else {v: i for i, v in enumerate(ids)}
        out = [0.0] * (self.size if ids is None else len(ids))
        for word in dict.fromkeys(words(query)):
            if word in self.idf:
                weight = self.idf[word]
                for i, tf in self.postings[word]:
                    pos = i if positions is None else positions.get(i)
                    if pos is not None:
                        out[pos] += weight * tf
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


def headers(texts, sources):
    """Use a file's name and first paragraph as its description."""
    names, bounds = [], []
    previous = None
    for i, (text, path) in enumerate(zip(texts, sources, strict=True)):
        if path != previous:
            names.append(Path(path).stem + "\n" + text)
            bounds.append(i)
            previous = path
    return BM25(names), [*bounds, len(texts)]


def candidates(scores, bounds, count):
    """Return original row IDs in source order. None means search all rows."""
    if count < 1 or len(bounds) != len(scores) + 1:
        raise ValueError("Check file count and passage offsets.")
    if count >= len(scores) or not any(scores):
        return None
    selected = sorted(order(scores)[:count])
    return [i for doc in selected for i in range(bounds[doc], bounds[doc + 1])]


def outside_match(scores, ids):
    """Only the single global winner can enter from an excluded file."""
    if ids is None or not scores:
        return None
    peak = max(scores)
    if peak <= 0:
        return None
    i = scores.index(peak)
    return i if i not in ids else None


def reserve(ranked, limit, extra):
    """Keep the original order up to the last slot."""
    if extra is None:
        return ranked[:limit]
    return [*ranked[: limit - 1], extra]


def rank(query, lexical, vectors=None, q=None, ids=None, *, global_scores=None):
    """Rank the selected rows. Map candidate positions to source IDs after fusion."""
    if lexical is None:
        scores = []
    elif global_scores is None:
        scores = lexical.score(query, ids)
    else:
        scores = global_scores if ids is None else [global_scores[i] for i in ids]
    by_word = order(scores)
    combined = by_word
    if vectors is not None:
        matrix = vectors if ids is None else vectors[ids]
        dense = order((matrix @ q).tolist())
        combined = fuse(scores, by_word, dense) if lexical is not None else dense
    return scores, by_word, combined


def lookup(
    texts,
    granite=None,
    cache=None,
    method=None,
    *,
    sources=None,
    shortlist=None,
    outside=False,
):
    if method is None:
        method = "fusion" if granite else "bm25"
    if method not in ("bm25", "granite", "fusion"):
        raise ValueError("Unknown search method.")
    if method != "bm25" and not granite:
        raise ValueError("Pass --granite with the local Granite model folder.")
    if method == "bm25" and cache:
        raise ValueError("A cache is only used for Granite embeddings.")
    if outside and shortlist is None:
        raise ValueError("Use --outside with --shortlist.")
    if shortlist is not None:
        if shortlist < 1 or sources is None:
            raise ValueError("Use a positive shortlist and supply file names.")
        files, bounds = headers(texts, sources)
    words_index = BM25(texts) if method != "granite" or outside else None
    lexical = words_index if method != "granite" else None
    docs = None
    if method != "bm25":
        import torch

        from features import encode, encoder

        torch.set_num_threads(6)
        model = encoder(granite, "granite")
        docs = encode(model, texts, "granite", cache=cache).double()
        docs = docs / docs.norm(dim=1, keepdim=True)

    def find(query, limit=5, *, details=False):
        if not query.strip() or limit < 1:
            raise ValueError("Use a nonempty query and positive limit.")
        if outside and limit < 2:
            raise ValueError("Use at least two results with --outside.")
        ids = candidates(files.score(query), bounds, shortlist) if shortlist else None
        global_scores = (
            words_index.score(query) if outside and ids is not None else None
        )
        extra = outside_match(global_scores, ids)
        q = None
        if docs is not None:
            vec = model([query], True)[0].double()
            q = vec / vec.norm()
        scores, _, ranked = rank(
            query, lexical, docs, q, ids, global_scores=global_scores
        )
        found = [
            i if ids is None else ids[i]
            for i in ranked[:limit]
            if method != "bm25" or scores[i] > 0
        ]

        results = reserve(found, limit, extra)
        return (results, extra) if details else results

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
    p.add_argument(
        "--shortlist",
        type=int,
        metavar="N",
        help="Search the N best files by filename and first paragraph. Defaults to all files.",
    )
    p.add_argument(
        "--outside",
        action="store_true",
        help="With --shortlist, reserve the last slot if the best word match is in another file.",
    )
    a = p.parse_args()
    try:
        docs = list(paragraphs(a.path))
        if not docs:
            raise ValueError("No nonempty .md or .txt passages found.")
        find = lookup(
            [t for _, t in docs],
            a.granite,
            a.cache,
            a.method,
            sources=[location.rsplit(":", 1)[0] for location, _ in docs],
            shortlist=a.shortlist,
            outside=a.outside,
        )
        if a.query is None and sys.stdin.isatty():
            print("Type a query. Submit an empty line to exit.")
        for query in [a.query] if a.query is not None else sys.stdin:
            if a.query is None and not query.strip():
                break
            found, extra = find(query, a.limit, details=True)
            if not found:
                print("No matching words.")
            for i in found:
                if i == extra:
                    print("[Outside shortlist]", end=" ")
                print(*docs[i], sep="  ")
            print(flush=True)
    except (OSError, ValueError, ImportError) as exc:
        p.error(str(exc))
