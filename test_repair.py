# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import protocol
import repair as r
import repair_reader as reader
import repair_study as study
from research.repair import verify


class Local(unittest.TestCase):
    def test_sides(self):
        plan = {"original": ["old"], "edited": ["new"]}
        self.assertEqual(r.choices(plan), ["old", "new"])
        for bad in (
            None,
            [],
            {},
            {**plan, "keys": []},
            {**plan, "original": []},
            {**plan, "edited": [" old "]},
            {**plan, "edited": [""]},
            {**plan, "edited": ["x" * 4097]},
            {**plan, "edited": list(map(str, range(48)))},
        ):
            with self.assertRaises(ValueError):
                r.choices(bad)

    def test_no_overwrites_or_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            for out in (src, src / "new"):
                with self.assertRaisesRegex(ValueError, "new folder"):
                    r.fit(src, src, study.plan(), out, None)
            with self.assertRaisesRegex(ValueError, "separate"):
                r.fit(
                    src / "model",
                    src / "source",
                    study.plan(),
                    src / "copy",
                    None,
                    check=study.cases(),
                )
            self.assertEqual(list(src.iterdir()), [])

    def test_private_page(self):
        part = {"replies": ["<script>", "safe"], "limited": []}
        data = {
            "plan": {"original": ["<img>"], "edited": ["new"]},
            "arms": {
                s: {"choices": copy.deepcopy(part)}
                for s in ("original", "edited", "repair")
            },
            "check": [],
        }
        data["arms"]["repair"]["choices"]["limited"] = [2]
        page = r.replay_page(data)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img>", page)
        self.assertIn("1 of 2 choices matched", page)
        self.assertIn("token limit", page)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
class Weights(unittest.TestCase):
    def test_constraints_and_matched_length(self):
        import torch

        a = torch.tensor([[2.0, 3.0, 1.0, -1.0]])
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        updated = r.adjust(a, x, 1)
        self.assertTrue(
            torch.allclose(updated, torch.tensor([[0.0, 5.0, 1.0, -1.0]]), atol=1e-6)
        )
        self.assertTrue(torch.equal(x @ a.T, torch.tensor([[2.0], [5.0]])))
        other = r.control(a, updated)
        self.assertTrue(torch.equal(other, r.control(a, updated)))
        self.assertTrue(torch.allclose(other.norm(), updated.norm()))
        self.assertTrue(torch.allclose((other - a).norm(), (updated - a).norm()))
        self.assertFalse(torch.allclose(other, updated))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            r.adjust(a, torch.stack([x[0], x[0]]), 1)
        for inputs in (x * float("nan"), x[:, 1:], torch.zeros_like(x)):
            with self.assertRaises(ValueError):
                r.adjust(a, inputs, 1)

    def test_only_one_active_factor(self):
        import torch

        name = "base_model.model.model.layers.1.mlp.down_proj.lora_"
        keys = [name + k + ".weight" for k in "AB"]
        state = {keys[0]: torch.ones(1, 3), keys[1]: torch.ones(4, 1)}
        self.assertEqual(r.factor(state), (keys[0], 1))
        with self.assertRaises(ValueError):
            r.factor(
                {
                    **state,
                    **{k.replace("layers.1", "layers.2"): t for k, t in state.items()},
                }
            )
        for corrupt in (
            torch.zeros(1, 3),
            torch.full((1, 3), float("nan")),
            torch.ones(4, 3),
        ):
            with self.assertRaises(ValueError):
                r.factor({**state, keys[0]: corrupt})

    def test_hook_cleanup(self):
        import torch

        layer = torch.nn.Linear(2, 3)

        class Model:
            device = "cpu"

            def model(self, **kwargs):
                raise RuntimeError("interrupted")

        class Batch(dict):
            input_ids = torch.ones(1, 3)

        with (
            patch.object(r, "batches", return_value=[Batch()]),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            r.capture(Model(), None, layer, ["a"], r.Compute())
        self.assertFalse(layer._forward_pre_hooks)


class Study(unittest.TestCase):
    def test_inputs(self):
        study.check_inputs()
        self.assertEqual(protocol.cases(study.HERE / "new.json"), study.cases()[16:])
        self.assertEqual(len(set(protocol.prompts(study.cases()))), 120)
        self.assertEqual(len(r.choices(study.plan())), 6)
        self.assertFalse(
            set(r.choices(study.plan())) & set(protocol.prompts(study.cases()[16:]))
        )
        self.assertEqual(
            len(protocol.matched_sets(protocol.cases(study.HERE / "five.json"))), 5
        )

    def test_fit_and_raw_guards(self):
        raw = r.read(study.HERE / "gpu.json")
        for arm in ("original", "reload", "zero", "restored"):
            bad = copy.deepcopy(raw)
            bad["arms"][arm]["replies"][0] = "wrong"
            with self.assertRaises(ValueError):
                study.audit(bad, "gpu")
        for field in ("before", "after"):
            bad = copy.deepcopy(raw)
            bad["fit"][field][-1] += 0.01
            with self.assertRaisesRegex(ValueError, "targets"):
                study.audit(bad, "gpu")
        raw["cards"]["repair"]["limited"] = [False]
        with self.assertRaises(ValueError):
            study.audit(raw, "gpu")

    def test_same_files(self):
        runs = reader.published()
        runs["cpu"]["fit"]["copies"]["repair"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "same saved"):
            study.report(runs)

    def test_exact(self):
        run = reader.published()["cpu"]
        self.assertEqual(reader.exact(run)["metrics"]["correct"], 107)
        run["arms"]["original"]["replies"][14] = "bad"
        with self.assertRaisesRegex(ValueError, "exception list"):
            reader.exact(run)

    def test_control_independent(self):
        runs = reader.published()
        scores = study.report(runs)
        self.assertFalse(scores["advance"])
        self.assertTrue(scores["checks"]["gpu"]["six"])
        self.assertFalse(scores["checks"]["gpu"]["fresh"])
        self.assertFalse(scores["checks"]["gpu"]["style"])
        self.assertNotIn("mac", scores["checks"])
        self.assertEqual(set(reader.five()), set(reader.MODELS))

    @unittest.skipUnless(__debug__, "Verifier uses assertions.")
    def test_independent(self):
        report = study.report(reader.published())
        n, _ = verify.verify(report)
        self.assertEqual(n, 2787 + (240 if "mac" in report["hosts"] else 0))
        report["hosts"]["cpu"]["scores"]["repair"]["kept"].append(121)
        with self.assertRaises(AssertionError):
            verify.verify(report)


class Routing(unittest.TestCase):
    def test_one_pass_unless_mixed(self):
        from contextlib import contextmanager

        import run

        class Adapter:
            on = True

            @contextmanager
            def disable_adapter(self):
                self.on = False
                try:
                    yield
                finally:
                    self.on = True

        model = Adapter()

        def generate(m, tok, inputs, tokens):
            return [("old" if m.on else "plain") + str(i) for i in inputs]

        for flags, expected, calls in [
            ([True, False], ["plain0", "old1"], 2),
            ([False, False], ["old0", "old1"], 1),
            ([True, True], ["plain0", "plain1"], 1),
        ]:
            with patch.object(run, "generate_batch", side_effect=generate) as g:
                self.assertEqual(
                    run.route_batch(model, None, range(2), 12, flags), expected
                )
                self.assertEqual(g.call_count, calls)
                self.assertTrue(model.on)

    def test_no_routing_without_adapter(self):
        from run import hf

        for kwargs in (
            {},
            {"adapter": "unused", "zero": True},
            {"adapter": "unused", "checks": ["x"]},
        ):
            with self.assertRaisesRegex(ValueError, "active adapter"):
                next(hf(None, [protocol.SYSTEM], [], exceptions=study.plan(), **kwargs))
