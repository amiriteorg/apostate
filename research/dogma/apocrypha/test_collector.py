# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test score capture against a simulated Muse prefix. Requires PyTorch, no weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import study_run as run
import torch


class Model(torch.nn.Module):
    def forward(self, ids):
        scores = torch.nn.functional.one_hot(torch.tensor(ids), 400)
        return SimpleNamespace(logits=scores.float().unsqueeze(1))


class Collector(unittest.TestCase):
    def collect(self, name, wrong=False):
        pin = run.pins()[name]
        y, n, u = pin["codes"]
        model = Model()

        def mock_generate(*args, share, **kwargs):
            self.assertEqual(share, name == "muse")
            if share:
                model([u])
            model([y, n])
            model([n, u])
            return [[t, pin["stops"][0]] for t in (u if wrong else y, n)]

        tok = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]))
        with (
            patch.object(run, "encode", return_value=None),
            patch.object(run.c, "generate", mock_generate),
        ):
            try:
                return list(
                    run.generate(name, "test", model, model, tok, run.QUESTIONS[:2])
                )
            finally:
                self.assertFalse(model._forward_hooks)

    def test_only_first_real_batch_counts(self):
        for name in ("qwen", "muse"):
            rows = self.collect(name)
            self.assertEqual([x["logits"] for x in rows], [[1, 0, 0], [0, 1, 0]])

    def test_inconsistent_generation_stops(self):
        with self.assertRaisesRegex(ValueError, "Greedy token mismatch"):
            self.collect("muse", wrong=True)


if __name__ == "__main__":
    unittest.main()
