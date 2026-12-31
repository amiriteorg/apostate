# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apostate Concordance. Search a local text file and inspect withheld matches."""

import argparse
import json
from pathlib import Path

from capture import blocks, load, sha
from policy import accept, best, calibrate, check_labels, number
from policy import same_name as name_matches

from archive import HERE, compact, digest


def notes(path):
    docs = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if len(docs) < 3 or not all(docs) or len(set(docs)) != len(docs):
        raise ValueError(
            "Use at least three different notes with one per line and no empty lines."
        )
    return docs


def rankings(q, d):
    import torch

    scores = q @ d.T
    if d.shape[0] < 3 or not torch.isfinite(scores).all():
        raise ValueError("Invalid index.")
    idx = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :3]
    return [
        [[i + 1, s] for i, s in zip(row, sim, strict=True)]
        for row, sim in zip(idx.tolist(), scores.gather(1, idx).tolist(), strict=True)
    ]


def bundle(folder):
    files = [
        "model.safetensors",
        "config.json",
        "config_sentence_transformers.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    return digest([sha(folder / name) for name in files])


def save(path, docs, vectors, rule, model):
    from safetensors.torch import save

    data = save(
        {"notes": vectors.contiguous()},
        metadata={"model": model, "notes": digest(docs), "policy": compact(rule)},
    )
    with path.open("xb") as f:
        f.write(data)


def read(path, docs, model):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("model") != model or meta.get("notes") != digest(docs):
            raise ValueError("Notes or encoder changed. Rebuild the index.")
        v = f.get_tensor("notes")
        rule = json.loads(meta["policy"])
    if (
        v.dtype != torch.float32
        or v.shape != (len(docs), 1024)
        or not torch.allclose(v.norm(dim=1), torch.ones(len(docs)), atol=1e-5)
        or rule.get("metric") not in ("score", "gap")
        or not number(rule.get("threshold"))
    ):
        raise ValueError("Invalid vectors or cutoff.")
    return v, rule


class Encoder:
    def __init__(self, model, threads):
        import torch

        if threads < 1:
            raise ValueError("Use positive threads.")
        torch.set_num_threads(threads)
        self.id = bundle(model)
        self.model, self.tok, self.prefix = load(model, threads)

    def encode(self, texts, *, queries=False):
        import torch

        if not texts or not all(isinstance(s, str) and s.strip() for s in texts):
            raise ValueError("Enter a question or note.")
        strings = [self.prefix + s for s in texts] if queries else texts
        return torch.cat(list(blocks(self.model, self.tok, strings)))

    def index(self, path, docs, examples):
        if path.exists():
            raise FileExistsError(path)
        check_labels(examples, len(docs))
        d = self.encode(docs)
        q = self.encode([a["query"] for a in examples], queries=True)
        rule = calibrate(rankings(q, d), examples, len(docs))
        save(path, docs, d, rule, self.id)
        return rule


class Search:
    def __init__(self, folder=HERE, *, path=None, index=None, threads=3):
        self.people = (
            json.loads((folder / "people.json").read_bytes())
            if path is None and (folder / "people.json").is_file()
            else None
        )
        self.docs = notes(path or folder / "notes.txt")
        self.encoder = Encoder(folder, threads)
        self.vectors, self.rule = read(
            index or folder / "index.safetensors", self.docs, self.encoder.id
        )

    def ask(self, question, *, without=None, show_best=False, same_name=False):
        if without is not None and (
            type(without) is not int or not 1 <= without <= len(self.docs)
        ):
            raise ValueError("Unknown note number.")
        rank = rankings(self.encoder.encode([question], queries=True), self.vectors)[0]
        top = best(rank, without)
        candidate = {"line": top["line"], "text": self.docs[top["line"] - 1]}
        out = {
            "result": candidate if accept(top, self.rule) else None,
            "score": top["score"],
            "gap": top["gap"],
            "metric": self.rule["metric"],
            "threshold": self.rule["threshold"],
        }
        if same_name:
            if not self.people:
                raise ValueError("The name check requires the bundled archive.")
            out["name_match"] = name_matches(question, top["line"], self.people)
            if not out["name_match"]:
                out["result"] = None
        if show_best:
            out["candidate"] = candidate
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=HERE)
    p.add_argument("--threads", type=int, default=3)
    subs = p.add_subparsers(dest="action", required=True)
    s = subs.add_parser(
        "index", help="Build a new index from local notes and labeled questions."
    )
    s.add_argument("notes", type=Path)
    s.add_argument(
        "examples", type=Path, help="JSONL records with query and one-based line."
    )
    s.add_argument("output", type=Path)
    s = subs.add_parser("ask", help="Search the saved index.")
    s.add_argument("question")
    s.add_argument("--notes", type=Path)
    s.add_argument("--index", type=Path)
    s.add_argument(
        "--same-name",
        action="store_true",
        help="Require one matching full name in the bundled archive.",
    )
    s.add_argument("--without", type=int, help="Temporarily exclude one numbered line.")
    s.add_argument(
        "--show-best",
        action="store_true",
        help="Show the nearest candidate even when withheld.",
    )
    a = p.parse_args()
    try:
        if a.action == "index":
            docs = notes(a.notes)
            examples = [
                json.loads(line)
                for line in a.examples.read_text(encoding="utf-8").splitlines()
            ]
            result = Encoder(a.model, a.threads).index(a.output, docs, examples)
        else:
            db = Search(a.model, path=a.notes, index=a.index, threads=a.threads)
            result = db.ask(
                a.question,
                without=a.without,
                show_best=a.show_best,
                same_name=a.same_name,
            )
        print(compact(result))
    except (OSError, ValueError) as e:
        p.error(str(e))
