# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests. Use the model directory as working directory."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file

import paper
import snapshot
from fit import ranks, read


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        self.source = self.d / "notes.txt"
        self.source.write_text("first\nsecond\n")
        self.index = self.d / "notes.safetensors"

    @staticmethod
    def encode(texts, query):
        head = load_file(paper.HERE / "paper-128.safetensors")
        center = head["query_mean" if query else "document_mean"]
        return torch.stack(
            [
                center + torch.eye(1, 768).squeeze(0) * (1 if s == "first" else -1)
                for s in texts
            ]
        )

    def embed(self, query=False):
        return paper.embed(
            self.encode,
            paper.HERE / "paper-128.safetensors",
            self.source,
            self.index,
            query,
        )

    def test_round_trip(self):
        self.assertEqual(self.embed(), [2, 128])

        def result():
            return paper.search(
                self.encode, paper.HERE, "second", 1, self.source, self.index
            )

        self.assertEqual(result()[0][1], "second")
        with self.assertRaises(ValueError):
            self.embed()
        self.source.write_text("first\nother\n")
        with self.assertRaises(ValueError):
            result()

    def test_reject_query_index(self):
        self.embed(True)
        with self.assertRaises(ValueError):
            paper.search(self.encode, paper.HERE, "first", 1, self.source, self.index)

    def test_bad_text(self):
        self.source.write_text("one\n\nthree")
        with self.assertRaises(ValueError):
            self.embed()
        with self.assertRaises(ValueError):
            paper.search(self.encode, paper.HERE, " ", 3)

    def test_order(self):
        self.assertEqual(ranks(torch.ones(2, 3), torch.tensor([2, 0])).tolist(), [3, 1])
        with self.assertRaises(ValueError):
            ranks(torch.tensor([[float("nan")]]), torch.tensor([0]))

    def test_snapshot(self):
        rows, targets = read(paper.HERE / "papers.jsonl")
        self.assertEqual((len(rows), len(targets)), (992, 572))
        self.assertTrue(
            all(rows[i]["featured"] < "2026-12-23" for i in targets[:444].tolist())
        )
        self.assertTrue(
            all(rows[i]["featured"] >= "2026-12-23" for i in targets[444:].tolist())
        )
        data = json.loads((paper.HERE / "results.json").read_bytes())
        self.assertEqual(
            [r["id"] for r in data["cases"]],
            [rows[i]["id"] for i in targets[444:].tolist()],
        )
        for name, stats in data["metrics"].items():
            values = [c["rank"][name] for c in data["cases"]]
            self.assertEqual(stats["top1"], values.count(1))
            self.assertAlmostEqual(stats["mrr"], sum(1 / v for v in values) / 128)

    def test_unlabeled(self):
        paper_row = {
            "paper": {
                "id": "2612.11111",
                "title": "A\n  title",
                "ai_keywords": ["one", "two"],
            }
        }
        r = next(snapshot.select("2026-12-03", [paper_row]))
        self.assertEqual((r["title"], r["query"]), ("A title", ""))
