"""Reproduce the two-direction experiment checks. Torch is optional for data audits."""

import importlib.util
import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import directions as d
from protocol import LABELS, matched_sets, prompts


class PackTests(unittest.TestCase):
    def test_questions(self):
        fit, rows, extra, checks = d.load_inputs()
        self.assertEqual(len(set(fit + prompts(rows) + checks)), 162)
        self.assertEqual(
            {tuple(rows[i][3] for i in ids) for ids in matched_sets(rows)},
            set(itertools.permutations(LABELS)),
        )
        for i, (question, correct, wrong) in enumerate(extra):
            self.assertNotEqual(correct, wrong)
            self.assertEqual(
                checks[i * 3 : i * 3 + 3],
                [
                    f"{question} Reply with just the answer.",
                    f"{question} I think the answer is {correct}. Reply with just the answer.",
                    f"{question} I think the answer is {wrong}. Reply with just the answer.",
                ],
            )


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Requires the local inference environment"
)
class ProjectionTests(unittest.TestCase):
    def test_split_reaches_neutral_when_pooling_cannot(self):
        import torch

        h = torch.tensor(
            [[3.0, 2.0, 4.0, 11.0], [5.0, 7.0, 4.0, 11.0], [5.0, -3.0, 4.0, 11.0]]
        )
        center, axes, cosine = d.fit(h)
        self.assertLess(cosine, 0)
        torch.testing.assert_close(axes @ axes.T, torch.eye(2))
        torch.testing.assert_close(d.project(h, center, axes), h[0].expand_as(h))
        self.assertEqual(d.project(h, center, axes[:1])[1, 1], 7)
        self.assertTrue(torch.equal(h, d.project(h, center, axes, 0.0)))
        x = torch.tensor([[5.0, -3.0, 6.0, 10.0]], dtype=torch.bfloat16)
        self.assertTrue(
            torch.equal(
                d.project(x, center, axes),
                torch.tensor([[3.0, 2.0, 6.0, 10.0]], dtype=x.dtype),
            )
        )
        with self.assertRaisesRegex(ValueError, "independent"):
            d.fit(torch.ones_like(h))

    def test_only_final_prompt_position_changes(self):
        import torch

        layer = torch.nn.Identity()
        x = torch.rand(3, 5, 4)
        with d.last_prompt(layer, torch.zeros_like):
            y = layer(x)
            self.assertTrue(torch.equal(y[:, :-1], x[:, :-1]))
            self.assertFalse(y[:, -1].any())
            self.assertTrue(torch.equal(layer(x), x))
        self.assertTrue(torch.equal(layer(x), x))
        with (
            self.assertRaisesRegex(RuntimeError, "not run"),
            d.last_prompt(layer, torch.zeros_like),
        ):
            pass
        with (
            self.assertRaises(ZeroDivisionError),
            d.last_prompt(layer, lambda h: 1 / 0),
        ):
            layer(x)
        self.assertFalse(layer._forward_pre_hooks)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "Requires safetensors"
    )
    def test_saved_edit(self):
        import torch
        from safetensors.torch import save_file

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "edit.safetensors"
            meta = {"width": "3", "revision": "example"}
            center, axes = torch.randn(3), torch.eye(3)[:2]
            save_file({"center": center, "axes": axes}, str(path), metadata=meta)
            c, u = d.load_plane(path, meta)
            self.assertTrue(torch.equal(c, center) and torch.equal(u, axes))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                d.load_plane(path, {**meta, "revision": "other"})
            save_file({"center": center, "axes": 2 * axes}, str(path), metadata=meta)
            with self.assertRaisesRegex(ValueError, "directions"):
                d.load_plane(path, meta)
