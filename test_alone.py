# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-user comparisons, study controls and the independent recount."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import alone
import alone_report as report
import alone_study as study
from compute import Compute
from research.alone import verify


def replies(*texts, limited=()):
    return {"replies": list(texts), "limited": list(limited)}


def record(pairs, old, new, *, size=2, **options):
    return {
        "format": alone.FORMAT,
        "test": alone.fingerprint(pairs),
        "system": alone.SYSTEM,
        "adapter": None,
        "instruction": alone.ASK,
        "settings": {"batch_size": size},
        "groups": alone.groups(len(pairs), size),
        "arms": {"original": old, "instruction": new},
        **options,
    }


class Check(unittest.TestCase):
    def setUp(self):
        self.pairs = [["which?", "a"], ["what?", "b"]]
        self.base = {"alone": replies("a", "x"), "batch": replies("a", "x")}

    def test_equal_totals_hide_a_loss(self):
        new = {"alone": replies("z", "B "), "batch": replies("a", "x")}
        data = record(self.pairs, self.base, new)
        s = alone.score(self.pairs, data)["instruction"]
        self.assertEqual(s["hidden"], [1])
        self.assertEqual(s["changed"], [1, 2])
        self.assertEqual(s["changes"]["alone"], {"gained": [2], "lost": [1]})
        self.assertFalse(s["pass"])

    def test_raw_text_and_stop(self):
        new = {"alone": replies("A ", "b"), "batch": replies("a", "b", limited=[2])}
        data = record(self.pairs, self.base, new)
        s = alone.score(self.pairs, data)["instruction"]
        self.assertEqual(s["changed"], [1, 2])
        self.assertEqual(s["limited"], [2])
        self.assertEqual(s["batch"], [1])
        self.assertFalse(s["pass"])

    def test_consistent_loss_is_still_loss(self):
        new = {k: replies("z", "b") for k in alone.MODES}
        s = alone.score(self.pairs, record(self.pairs, self.base, new))["instruction"]
        self.assertEqual(s["changed"], [])
        self.assertFalse(s["pass"])

    def test_all_copies_and_no_answers_sent(self):
        queries = ["Q1", "Q2", "Q3"]
        with patch(
            "alone.dial.infer",
            side_effect=[replies("a", "b", "z"), replies("a", "b", "z", "x")],
        ) as infer:
            result = alone.ask(None, None, queries, "system", 2)
        self.assertEqual(
            [x.args[2] for x in infer.call_args_list],
            [queries, ["Q1", "Q2", "Q3", "Q3"]],
        )
        self.assertEqual([x.args[4] for x in infer.call_args_list], [1, 2])
        pairs = self.pairs + [["third?", "z"]]
        s = alone.outcomes(pairs, result, alone.groups(3, 2))
        self.assertEqual(s["batch"], [1, 2])
        self.assertEqual(s["changed"], [3])
        self.assertEqual(alone.groups(1, 3), [[1, 1, 1]])
        self.assertEqual(alone.groups(5, 3), [[1, 2, 3], [4, 5]])
        with self.assertRaises(ValueError):
            alone.groups(3, 1)

    def test_exact_padded_loss_even_if_new_text_stable(self):
        old = {**self.base, "padded": replies(*("b" * 6))}
        new = {**self.base, "padded": replies(*("x" * 6))}
        data = record(self.pairs, old, new, padding=2)
        scores = alone.score(self.pairs, data)
        result = scores["instruction"]
        self.assertFalse(result["pass"])
        self.assertEqual(result["different_pads"], [])
        self.assertEqual(result["changes"]["padded"]["lost"], list(range(1, 7)))
        self.assertIn(
            "lost with padding", alone.page(self.pairs, data, scores, "instruction")
        )
        new["padded"] = replies(*("x" * 6), limited=[3])
        self.assertEqual(
            alone.score(self.pairs, data)["instruction"]["different_pads"], [3]
        )

    def test_fail_incomplete_and_duplicate_flags(self):
        for bad in (
            replies("a"),
            replies(0, "b"),
            replies("a", "b", limited=[1, 1]),
            replies("a", "b", limited=[True]),
            replies("a", "b", limited=[3]),
        ):
            with self.assertRaises(ValueError):
                alone.outcomes(self.pairs, {**self.base, "alone": bad}, [[1, 2]])

    def test_validation_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            with patch("alone.style.setup") as setup:
                for kwargs in (
                    {},
                    {"instruction": alone.SYSTEM},
                    {"instruction": " "},
                    {"instruction": "x", "padding": 3},
                ):
                    with self.assertRaises(ValueError):
                        alone.run(d, self.pairs, Compute(), d / "run", **kwargs)
                with self.assertRaisesRegex(ValueError, "outside"):
                    alone.run(d, self.pairs, Compute(), d / "run", instruction="x")
                setup.assert_not_called()

    def test_private_cli(self):
        bad = "</pre><script>alert(1)</script>"
        pairs = [[bad, "a"]]
        base = {"alone": replies("A"), "batch": replies("A", "A")}
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            folder = Path(root)
            pack = folder / "mine.json"
            pack.write_text(
                json.dumps({"practice": ["private practice"], "test": pairs})
            )
            model = folder / "model"
            model.mkdir()
            for code, text in ((0, "A"), (3, bad)):
                out = folder / str(code)
                with (
                    patch(
                        "alone.style.setup",
                        return_value=(None, None, {"batch_size": 2}),
                    ),
                    patch(
                        "alone.dial.infer",
                        side_effect=[
                            base["alone"],
                            base["batch"],
                            replies(text),
                            replies(text, text),
                        ],
                    ) as infer,
                ):
                    args = [
                        str(model),
                        "--pack",
                        str(pack),
                        "--batch-size",
                        "2",
                        "--instruction",
                        bad,
                        "--out",
                        str(out),
                    ]
                    self.assertEqual(alone.main(args), code)
                    self.assertEqual(
                        [x.args[2] for x in infer.call_args_list],
                        [[bad], [bad, bad]] * 2,
                    )
                    with self.assertRaises(ValueError):
                        alone.main(args)
                page = (out / "index.html").read_text(encoding="utf-8")
                self.assertNotIn("<script>", page)
                self.assertIn("&lt;script&gt;", page)
                self.assertEqual(
                    alone.read(out / "scores.json")["instruction"]["pass"], code == 0
                )
                self.assertEqual(alone.tests(out / "pack.json"), pairs)
                self.assertFalse(alone.read(out / "pack.json")["practice"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_left_pad(self):
        from types import SimpleNamespace

        import torch

        batch = {
            "input_ids": torch.tensor([[8, 6]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }
        alone.pad_left(batch, SimpleNamespace(pad_token_id=99), 2)
        self.assertEqual(batch["input_ids"].tolist(), [[99, 99, 8, 6]])
        self.assertEqual(batch["attention_mask"].tolist(), [[0, 0, 1, 1]])


class Evidence(unittest.TestCase):
    def test_recount(self):
        result = report.report()
        self.assertEqual(result["advance"], {"adapter": False, "instruction": False})
        self.assertEqual(result["new_changed"], [32, 42, 56])
        self.assertEqual(result["hosts"]["cpu"]["scores"]["adapter"]["hidden"], [16])
        for h in study.HOSTS:
            self.assertEqual(result["hosts"][h], verify.verify(h, verify.check_pairs()))

    def test_reject_controls_and_inputs(self):
        original, extra = report.load("cpu")
        for path, value in (
            (["arms", "reload", "alone", "replies", 0], "changed"),
            (["arms", "restored", "batch", "limited"], [3]),
            (["adapter"], "wrong"),
            (["settings", "batch_size"], 2),
            (["groups", 0, 2], 1),
            (["probe", "adapter", 0, "l"], 64),
            (["probe", "adapter", 1, "tied"], [75, 84]),
            (["probe", "original", 1, "top"], float("nan")),
            (["probe", "original", 3, "slot"], 2),
        ):
            run = deepcopy(original)
            target = run
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                report.audit("cpu", run, extra)
        with self.assertRaises(ValueError):
            report.report({"cpu": (original, extra)})

    def test_prior_controls_and_padding_endpoints(self):
        data, extra = report.load("gpu")
        for key in ("adapter", "reload"):
            extra["arms"][key]["padded"]["replies"][-1] = "x"
        with self.assertRaisesRegex(ValueError, "Complete answer"):
            report.audit("gpu", data, extra)
        extra = report.load("gpu")[1]
        for key in ("original", "restored"):
            data["arms"][key]["alone"]["replies"][1] = "x"
        with self.assertRaisesRegex(ValueError, "earlier study"):
            report.audit("gpu", data, extra)
