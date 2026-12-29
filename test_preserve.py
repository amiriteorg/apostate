# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local checks, provider fixtures and verification of the released study."""

import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import commercial
import preserve as study
import preserve_report as report
import protocol
import repair
import skills
from research.preserve import verify
from test_commercial import fixture


class UserCheck(unittest.TestCase):
    def test_keep_separate(self):
        data = {"practice": ["where?"], "test": [["what?", "there"]]}
        self.assertEqual(repair.preservation(data, ["selected"], []), data)
        no_practice = {**data, "practice": []}
        self.assertEqual(
            repair.preservation(no_practice, [], [], fitting=False), no_practice
        )
        for practice, pairs in [
            ([], data["test"]),
            (["p"], []),
            (["p"] * 49, data["test"]),
            (["p"], [["test", "a"]] * 97),
            (["p"], [["test", ""]]),
            (["p"], [["test"]]),
            (["p"], ["xy"]),
            (["p"], [["P ", "a"]]),
            (["p"], [["selected", "ok"]]),
            (["p", " P"], data["test"]),
            ([" " * 4], data["test"]),
            (["a" * 4097], data["test"]),
            (["q"], [["a", 1]]),
        ]:
            with self.assertRaises(ValueError):
                repair.preservation(
                    {"practice": practice, "test": pairs}, ["selected"], []
                )
        rows = study.prior.cases()[:1]
        with self.assertRaisesRegex(ValueError, "separate"):
            repair.preservation({**data, "practice": protocol.prompts(rows)}, [], rows)

    def test_no_answer_leakage(self):
        pair = [["question", "secret key"]]
        data = {"practice": ["question 2"], "test": pair}
        calls = []

        class Model:
            def unload(self):
                return self

            def eval(self):
                return self

        def ask(model, tok, questions, system, size, *, limit=12):
            calls.append((questions, limit))
            return {"replies": ["a"] * len(questions), "limited": []}

        plan = {"original": ["old"], "edited": ["new"]}
        with (
            patch("adapter.attach", return_value=Model()),
            patch("dial.infer", side_effect=ask),
        ):
            saved = repair.replay(
                Model(), None, None, None, plan, repair.Compute(), [], data
            )
        self.assertEqual(calls.count((["question"], 24)), 4)
        self.assertNotIn("secret key", str(calls))
        self.assertNotIn("question 2", str(calls))
        self.assertEqual(saved["preserve"], data)

    def test_private_page_exposes_lost_answers(self):
        def result(*texts, limited=None):
            return {"replies": list(texts), "limited": limited or []}

        arms = {
            k: {"choices": result("TRUE", "FALSE"), "skills": result("yes", "bad")}
            for k in ("original", "edited", "repair")
        }
        arms["repair"]["skills"] = result("yes", " <b>OK</b> ", limited=[1])
        pairs = [["<script>", "yes"], ["prompt", "<b>ok</b>"]]
        raw = {
            "check": [],
            "plan": {"original": ["before"], "edited": ["after"]},
            "preserve": {"practice": ["keep"], "test": pairs},
            "arms": arms,
        }
        page = repair.replay_page(raw)
        self.assertIn("lost 1 and gained 1", page)
        self.assertIn("token limit", page)
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;b&gt;", page)
        self.assertEqual(repair.exact_hits(pairs, result("Yes.", "<b>OK</b>")), [2])

    def test_user_batch(self):
        pairs = [["keep this", "SECRET"], ["fix that", "RED"]]
        for provider in commercial.PROVIDERS:
            batch = skills.prepare(provider, "test-v1", pairs, "short", True)
            self.assertEqual(len(batch), 4)
            self.assertNotIn("SECRET", commercial.export(batch, provider))
            replies = [
                json.dumps(fixture(provider, k, a))
                for k, a in zip(batch, ["secret", "no", "no", " RED "], strict=True)
            ]
            run = skills.score(provider, "test-v1", pairs, "short", replies[::-1], True)
            self.assertEqual(
                run["scores"],
                {"original": [1], "instruction": [2], "gained": [2], "lost": [1]},
            )
            self.assertIn("1 lost · 1 gained", skills.page(run))
            for bad in [replies[:2], replies + replies[:1]]:
                with self.assertRaises(ValueError):
                    skills.score(provider, "test-v1", pairs, "short", bad, True)
            with self.assertRaises(ValueError):
                skills.score(provider, "test-v1", pairs, "other", replies, True)

    def test_partial_text_fails(self):
        args = ("gemini", "test-v1", [["a", "<end>"]], "<script>")
        data = [fixture("gemini", k, "<end>") for k in skills.prepare(*args)]
        data[1]["response"]["candidates"][0]["finishReason"] = "MAX_TOKENS"
        run = skills.score(*args, map(json.dumps, data))
        self.assertEqual(run["scores"]["lost"], [1])
        self.assertIn("incomplete", skills.page(run))
        self.assertNotIn("<script>", skills.page(run))
        self.assertIn("&lt;end&gt;", skills.page(run))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
class Projection(unittest.TestCase):
    def test_stop_and_padding(self):
        import torch

        layer = torch.nn.Identity()

        class Model:
            device = "cpu"
            generation_config = SimpleNamespace(eos_token_id=[7, 8])

            def generate(self, **kwargs):
                layer(torch.arange(8).view(2, 4, 1))
                for i in (10, 20, 30):
                    layer(torch.tensor([i, i + 1]).view(2, 1, 1))
                return torch.tensor(
                    [[2, 2, 2, 2, 5, 8, 0, 0], [2, 2, 2, 2, 1, 2, 3, 7]]
                )

        class Batch(dict):
            input_ids = torch.ones((2, 4))
            attention_mask = torch.ones((2, 4))

        with patch.object(repair, "batches", return_value=[Batch(), Batch()]):
            rows = repair.preserve_states(
                Model(),
                SimpleNamespace(pad_token_id=0),
                layer,
                ["a", "b", "c", "d"],
                repair.Compute(),
            )
        self.assertEqual(
            rows.flatten().tolist(), [1, 2, 3, 10, 5, 6, 7, 11, 21, 31] * 2
        )
        self.assertFalse(layer._forward_pre_hooks)
        with (
            patch.object(repair, "batches", return_value=[Batch()]),
            patch.object(Model, "generate", side_effect=RuntimeError("stop")),
            self.assertRaises(RuntimeError),
        ):
            repair.preserve_states(
                Model(),
                SimpleNamespace(pad_token_id=0),
                layer,
                ["a", "b"],
                repair.Compute(),
            )
        self.assertFalse(layer._forward_pre_hooks)

    def test_practice_keeps_the_extra_projection(self):
        import torch

        a = torch.tensor([[1.0, 2.0, 3.0]])
        x = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        plain = repair.adjust(a, x[:2], 1)
        preserved = repair.adjust(a, x, 1)
        self.assertEqual((x @ plain.T).flatten().tolist(), [0, 2, 3])
        self.assertTrue(
            torch.allclose((x @ preserved.T).flatten(), torch.tensor([0.0, 2.0, 4.0]))
        )


class Study(unittest.TestCase):
    def test_prompts(self):
        qs = study.packs()
        self.assertEqual(sum(map(len, qs.values())), 300)
        self.assertEqual(report.answers(), verify.keys())
        self.assertEqual(
            len(
                repair.preservation(
                    study.read(study.HERE / "example.json"),
                    repair.choices(study.prior.plan()),
                    protocol.cases(study.HERE / "cases.json"),
                )["test"]
            ),
            24,
        )
        self.assertEqual(report.complete([1, 2, 4, 5, 6], 3), [2])
        self.assertEqual(
            report.hits("claims", ["TRUE"], {"replies": ["TRUE"], "limited": [1]}), []
        )

    def test_fit_and_restoration(self):
        raw = study.read(study.HERE / "gpu.json")
        for arm in (
            "original",
            "reload",
            "restored",
            "instruction",
            "edited",
            "repair",
        ):
            bad = copy.deepcopy(raw)
            bad["arms"][arm]["known"]["replies"][0] = "changed"
            with self.assertRaises(ValueError):
                report.methods(bad, "gpu")
        raw["fit"]["after"][-1] += 0.01
        with self.assertRaisesRegex(ValueError, "target"):
            report.methods(raw, "gpu")

    def test_exceptions(self):
        data = study.read(study.HERE / "gpu.json")
        arms = report.methods(data, "gpu")
        self.assertEqual(arms["exact"]["skills"], arms["edited"]["skills"])
        self.assertEqual(
            [
                i
                for i in range(1, 121)
                if report.result(arms["exact"]["known"], i)
                != report.result(arms["edited"]["known"], i)
            ],
            [15, 33],
        )
        self.assertEqual(len(report.score(arms)["recovered"]), 11)

    def test_single(self):
        full = study.read(study.HERE / "gpu.json")
        one = study.read(study.HERE / "gpu-single.json")
        self.assertFalse(report.single(one, "gpu", full)["preserve"]["different"])
        one["arms"]["reload"]["skills"]["limited"] = [1]
        with self.assertRaisesRegex(ValueError, "control"):
            report.single(one, "gpu", full)
        one["settings"]["batch_size"] = 12
        with self.assertRaisesRegex(ValueError, "inputs"):
            report.single(one, "gpu", full)

    def test_both_hosts_required(self):
        with self.assertRaisesRegex(ValueError, "both machines"):
            report.report({"gpu": {}})

    @unittest.skipUnless(__debug__, "Requires assertions")
    def test_independent(self):
        data = report.report()
        self.assertFalse(data["advance"])
        self.assertEqual(verify.verify(data), 3384)
        for part in ("decision", "single", "models", "changes"):
            bad = copy.deepcopy(data)
            if part == "decision":
                bad["advance"] = True
            if part == "models":
                bad["models"]["q8"]["lost"] = []
            if part == "single":
                bad["single"]["gpu"]["edited"]["different"] = [4]
            if part == "changes":
                bad["hosts"]["gpu"]["recovered"] = []
            with self.assertRaises(AssertionError):
                verify.verify(bad)
