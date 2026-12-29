# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-row switching, controls, offline decisions and local file integrity."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mixed
import mixed_report as report
import mixed_study as study
import run
from research.mixed import rank4, verify


def replies(*texts, limited=()):
    return {"replies": list(texts), "limited": list(limited)}


class Wrapped:
    enabled = True

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def unload(self):
        self.unloaded = True


class Switch(unittest.TestCase):
    def test_exact_choice_and_limits(self):
        left = replies("same", "only left", "x", limited=[1, 2])
        right = replies("same", "b", "y", limited=[3])
        self.assertEqual(
            mixed.choose(left, right, [True, False, False]),
            replies("same", "b", "y", limited=[1, 3]),
        )
        with self.assertRaises(ValueError):
            mixed.choose(left, right, [True, False])
        with self.assertRaises(ValueError):
            mixed.choose(left, replies("a", "b", "c", limited=[0]), [True] * 3)

    def test_strict_requests(self):
        pair = [{"edit": v, "prompt": "Repeat"} for v in (False, True)]
        self.assertEqual(mixed.requests(pair), pair)
        for items in (
            None,
            {},
            [],
            ["a"],
            [{"edit": True}],
            [{"prompt": "x"}],
            [{"edit": 1, "prompt": "x"}],
            [{"edit": "false", "prompt": "z"}],
            [{"edit": True, "prompt": "  "}],
            [{"edit": True, "prompt": "Q", "key": "A"}],
        ):
            with self.assertRaises(ValueError):
                mixed.requests(items)
        for flags in ([], [1, 0], [False], [True] * 3):
            with self.assertRaises(ValueError):
                mixed.route(None, None, SimpleNamespace(input_ids=[0, 1]), 1, flags)

    def test_uniform_and_reference(self):
        model = Wrapped()
        inputs = SimpleNamespace(input_ids=[1, 2])
        calls = []

        def ask(m, *args, **kw):
            calls.append((m.enabled, kw))
            return replies("A", "B") if m.enabled else replies("C", "D")

        with patch("style.generate", side_effect=ask):
            for flags, goal in (
                ([True] * 2, "CD"),
                ([False] * 2, "AB"),
                ([True, False], "CB"),
            ):
                result = mixed.route(model, None, inputs, 5, flags)
                self.assertEqual("".join(result["replies"]), goal)
                self.assertTrue(model.enabled)
            self.assertEqual([x for x, _ in calls], [False, True, False, True])
            mixed.generate(model, None, inputs, 5, [True, False], "native")
            self.assertEqual(
                calls[-1], (True, {"adapter_names": ["__base__", "default"]})
            )
        with patch("mixed.route", return_value=replies("C", "B")) as fast:
            self.assertEqual(
                run.route_batch(model, None, inputs, 5, [True, False], one_pass=True),
                ["C", "B"],
            )
            fast.assert_called_once_with(model, None, inputs, 5, [True, False], "mask")
        with self.assertRaises(ValueError):
            next(run.hf(None, [], [], one_pass=True))

    def test_private_cli_and_cutoff_only_difference(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(StringIO()):
            root = Path(t)
            items = [{"prompt": "<script>Q</script>", "edit": v} for v in (False, True)]
            (root / "in.json").write_text(json.dumps(items))
            model = Wrapped()
            model.device = "cpu"
            args = [
                str(root / "base"),
                str(root / "edit"),
                "--requests",
                str(root / "in.json"),
                "--check",
                "--out",
                str(root / "results"),
            ]
            batch = SimpleNamespace(input_ids=[1, 2])
            with (
                patch("adapter.fingerprint", return_value="local"),
                patch("adapter.verify"),
                patch("adapter.attach", return_value=model),
                patch("style.setup", return_value=(model, None, {"batch_size": 6})),
                patch("run.batches", return_value=[batch]),
                patch(
                    "mixed.generate",
                    side_effect=[
                        {
                            "original": replies("left", "other"),
                            "edited": replies("other", "<script>B</script>"),
                        },
                        replies("left", "<script>B</script>", limited=[2]),
                    ],
                ),
            ):
                self.assertEqual(mixed.main(args), 3)
                with self.assertRaises(ValueError):
                    mixed.main(args)
            data = json.loads((root / "results/replies.json").read_text())
            self.assertEqual([r["different"] for r in data["rows"]], [False, True])
            self.assertTrue(model.unloaded)
            html = (root / "results/index.html").read_text(encoding="utf-8")
            self.assertIn("Check questions 2", html)
            self.assertIn("Cut short", html)
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;B", html)

    def test_only_mixed_groups_can_demonstrate_switching(self):
        def row(edit, edited):
            a = {"text": "same", "limited": False}
            return {
                "prompt": "Q",
                "edit": edit,
                "different": False,
                "answers": {
                    "original": a,
                    "edited": {**a, "text": edited},
                    "requested": a,
                    "mask": a,
                },
            }

        data = {
            "method": "check",
            "mixed_batches": 1,
            "settings": {"batch_size": 2},
            "rows": [row(True, "same"), row(False, "same"), row(False, "different")],
        }
        html = mixed.page(data)
        self.assertIn("switch ran on 2 of 3", html)
        self.assertIn("On 0 of those", html)
        self.assertIn("cannot tell", html)
        data["mixed_batches"] = 0
        data["settings"]["batch_size"] = 1
        html = mixed.page(data)
        self.assertIn("switch was never needed", html)
        self.assertNotIn("matched every", html)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_mask_every_layer_every_step_then_restore(self):
        import torch
        from torch import nn

        model = nn.Module()
        model.peft_config = {"default": object()}
        model.device = "cpu"
        model.blocks = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.lora_A = nn.ModuleDict({"default": nn.Identity()})
            layer.lora_B = nn.ModuleDict({"default": nn.Linear(2, 3, bias=False)})
            layer.merged = False
            layer.disable_adapters = False
            layer.active_adapters = ["default"]
            model.blocks.append(layer)
        model.eval()

        def apply(x):
            for layer in model.blocks:
                x = layer.lora_A.default(x)
            return x

        x = torch.arange(18, dtype=torch.float).reshape(3, 3, 2)
        with mixed.mask_rows(model, [False, True, False]):
            for tokens in (x, x[:, :1]):
                y = apply(tokens)
                self.assertTrue(torch.equal(y[[0, 2]], tokens[[0, 2]]))
                self.assertFalse(y[1].any())
        self.assertTrue(torch.equal(apply(x), x))
        with (
            self.assertRaisesRegex(ValueError, "activation row"),
            mixed.mask_rows(model, [True, False]),
        ):
            apply(x)
        with (
            self.assertRaisesRegex(ValueError, "skipped"),
            mixed.mask_rows(model, [True] * 3),
        ):
            pass
        model.blocks[1].merged = True
        with (
            self.assertRaisesRegex(ValueError, "unmerged"),
            mixed.mask_rows(model, [True] * 3),
        ):
            pass
        for layer in model.blocks:
            self.assertFalse(layer.lora_A.default._forward_hooks)


class Evidence(unittest.TestCase):
    def test_recount(self):
        data = report.report()
        self.assertEqual(data, verify.verify())
        self.assertEqual(study.expected("cpu")["questions"], verify.check_prompts())

    def test_rank_four_choices_and_controls(self):
        for model in ("q4", "q8"):
            with self.subTest(model=model):
                result = rank4.verify(model)
                before = rank4.prior(model, "before")["replies"]
                after = rank4.prior(model, "after")["replies"]
                changed = [
                    i
                    for i, (a, b) in enumerate(zip(before, after, strict=True), 1)
                    if a != b
                ]
                self.assertEqual(result["changed"], changed)
                self.assertEqual(result["first"], [])
                self.assertEqual(result["reverse"], [])
                for reverse, name in [(False, "check"), (True, "one-pass")]:
                    data = report.read(rank4.HERE / f"{model}-{name}.json")
                    self.assertEqual(
                        rank4.requests(model, reverse),
                        [
                            {"prompt": r["prompt"], "edit": r["edit"]}
                            for r in data["rows"]
                        ],
                    )

    def test_rank_four_catches_wrong_stop_or_wrong_choice(self):
        data = report.read(rank4.HERE / "q4-one-pass.json")
        row = data["rows"][-1]
        answer = row["answers"]["requested"]
        answer["limited"] = not answer["limited"]
        self.assertEqual(rank4.verify("q4", reverse=data)["reverse"], [81])
        row["edit"] = not row["edit"]
        with self.assertRaises(AssertionError):
            rank4.verify("q4", reverse=data)
        data = report.read(rank4.HERE / "q4-check.json")
        data["adapter"] = "different"
        with self.assertRaises(AssertionError):
            rank4.verify("q4", first=data)

    def test_invalid_study_inputs(self):
        raw = report.read(report.HERE / "gpu.json")
        for path, value in (
            (["adapter"], "wrong"),
            (["runs", 0, "plan"], "B"),
            (["runs", 1, "original", 0], 1),
            (["runs", 0, "seconds", "mask"], float("nan")),
            (["runs", 0, "order"], ["mask", "reference", "native"]),
            (["runs", 0, "answers", "mask", "limited"], [13]),
            (["runs", 0, "answers", "reference", "original", "replies", 0], "changed"),
            (["runs", 11, "answers", "reference", "edited", "replies", 0], "changed"),
            (["after", "edited_mask", "replies", 0], "changed"),
        ):
            data = deepcopy(raw)
            obj = data
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.assertRaises(ValueError):
                report.audit("gpu", data)
            with self.assertRaises(AssertionError):
                verify.verify_host("gpu", data)
        with self.assertRaises(ValueError):
            report.report({"gpu": raw})

    def test_cutoff_mismatch_and_slow_method_fail(self):
        data = report.load()
        for side in data.values():
            first = side["runs"][0]
            first["answers"]["mask"]["limited"] = [1]
            first["seconds"]["native"] = 10000.0
        result = report.report(data)
        self.assertEqual(result["choice"], "reference")
        self.assertIn(1, result["hosts"]["cpu"]["misses"]["mask"]["original"])
