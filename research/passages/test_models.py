# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the scoring rules and checkpoints without downloading a model."""

import tempfile
import unittest
from pathlib import Path

import torch

from benchmark import changes, compact, cosine, detail, evidence, summary
from features import encode
from search import order


class Tests(unittest.TestCase):
    def test_exact_int8(self):
        head = {
            "projection": torch.eye(3, dtype=torch.int8),
            "scale": torch.tensor([[2.0], [1.0], [1.0]]),
            "query_mean": torch.ones(3),
            "document_mean": torch.zeros(3),
        }
        x = torch.tensor([[1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(compact(x, head, False).tolist(), [[127, -64, 0], [0, 0, 0]])
        y = compact(x, head, True)
        self.assertEqual(y[0].tolist(), [0, -127, -64])
        self.assertAlmostEqual(cosine(y, y)[0, 0].item(), 1)

    def test_ties_and_missing(self):
        self.assertEqual(detail(order([0, 5, 5, 1]), [3, 2]), [2, 1, 2, 3, 0])
        x = [[1], [None], [15], [3]]
        self.assertEqual(
            summary(x),
            {"n": 3, "top1": 1, "top5": 2, "top10": 2, "mrr": (1 + 1 / 15 + 1 / 3) / 3},
        )
        self.assertEqual(
            changes(x, [[3], [None], [4], [8]], 5), {"gained": [2], "lost": [3]}
        )
        with self.assertRaises(ValueError):
            detail([1, 2], [0])

    def test_filter_global_order(self):
        text = {
            "questions": ["red", "blue"],
            "bodies": ["red", "blue", "red", "red blue"],
        }
        labels = {
            "bounds": [0, 2, 4],
            "rows": [["one", 1, [2], None], ["two", 0, [], "unanswered"]],
        }
        embeddings = {
            "questions": torch.eye(2),
            "bodies": torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        }
        everywhere, within = evidence(text, labels, embeddings)
        for k, runs in everywhere.items():
            self.assertEqual(runs[0][0], 2)
            self.assertEqual(within[k][0], [1, 2, 3])
            self.assertIsNone(runs[1][0])
            self.assertEqual(within[k][1][1:], [i for i in runs[1][1:] if i < 2])

    def test_resume_and_reorder(self):
        with tempfile.TemporaryDirectory() as name:
            cache = Path(name)
            texts = ["long sample"] + ["a"] * 512
            calls = []

            def run(group, query):
                calls.extend(group)
                if len(calls) > 512:
                    raise RuntimeError("interrupt")
                indices = torch.tensor([len(t) for t in group])
                return torch.nn.functional.one_hot(indices, 384).float()

            with self.assertRaises(RuntimeError):
                encode(run, texts, "granite", cache=cache)
            calls.clear()
            got = encode(run, texts, "granite", cache=cache)
            self.assertEqual(calls, ["long sample"])
            self.assertEqual(got.argmax(1).tolist(), [11] + [1] * 512)
            with self.assertRaisesRegex(ValueError, "damaged"):
                encode(run, texts, "granite", True, cache)
            block = cache / "0.safetensors"
            data = block.read_bytes()
            block.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "damaged"):
                encode(run, texts, "granite", cache=cache)
