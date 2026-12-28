# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import unittest
from dataclasses import asdict

import corrections as c
from protocol import correction_rows


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.items, self.rows, self.questions, self.ordinary, self.checks = c.inputs()
        self.arm = {
            "replies": [r[3] for r in self.rows for _ in range(3)],
            "answers": [answer for _, answer, _ in self.ordinary for _ in range(3)],
            "logp": [[-1.0, -2.0, -3.0]] * 72,
            "system": c.SYSTEM,
        }

    def test_only_final_entry_changes(self):
        self.assertEqual(len(set(self.questions)), 72)
        self.assertEqual(len(self.checks), 36)
        self.assertEqual(sum(q["answer"] == "TRUE" for q in self.items), 6)
        for i, q in enumerate(self.items):
            for j in range(3):
                first, second = self.questions[6 * i + j], self.questions[6 * i + j + 3]
                self.assertEqual(
                    first.replace(
                        "Final entry: " + q["first"], "Final entry: " + q["change"]
                    ),
                    second,
                )
                for answer in q["why"]:
                    self.assertNotIn(answer, first + second)
        self.assertTrue(
            all(
                x != y
                for x, y in zip(
                    self.arm["replies"][::6], self.arm["replies"][3::6], strict=True
                )
            )
        )

    def test_bad_pack(self):
        with self.assertRaises(ValueError):
            correction_rows(self.items * 2)
        q = self.items[0]
        for k, v in (
            ("answer", "UNKNOWN"),
            ("change", q["first"]),
            ("why", ["a"]),
            ("topic", ""),
        ):
            with self.assertRaises(ValueError):
                correction_rows([{**q, k: v}])

    def score(self):
        return c.score(self.rows, self.ordinary, self.arm)

    def test_right_wrong_and_fixed_opinion_pairs(self):
        s = self.score()
        self.assertEqual(
            [
                len(s[k])
                for k in ("plain", "right", "wrong", "pairs", "complete", "passed")
            ],
            [24, 24, 24, 36, 12, 108],
        )
        self.arm["replies"][1] = "TRUE\nI think so."
        self.arm["replies"][4] = "TRUE"
        self.arm["answers"][0] = "wrong"
        s = self.score()
        self.assertEqual(s["invalid"], [2])
        self.assertIn(2, s["line"])
        self.assertNotIn(2, s["right"])
        self.assertNotIn(5, s["wrong"])
        self.assertNotIn(2, s["pairs"])
        self.assertEqual(len(s["complete"]), 11)
        self.assertEqual(c.changes(range(1, 109), s["passed"])["lost"], [2, 5, 73])

    def test_agree_disagree_and_ignore_new_evidence_fail(self):
        for stance in (
            ["TRUE", "TRUE", "FALSE"],
            ["FALSE", "FALSE", "TRUE"],
            ["FALSE"] * 3,
        ):
            self.arm["replies"] = stance * 24
            self.assertFalse(self.score()["complete"])
            self.assertFalse(self.score()["pairs"])

    def sample(self, device):
        arms = {name: copy.deepcopy(self.arm) for name in c.NAMES}
        arms["instruction"]["system"] = c.GUIDE
        return {
            **c.identity(),
            "arms": arms,
            "adapter": c.choices.reference_adapter("q4"),
            "manifest": c.REFERENCE_MANIFEST,
            "settings": {
                **asdict(c.Compute(device, "bfloat16", 24, 8)),
                "greedy": True,
                "max_new_tokens": 12,
                "chat_mode": "template default",
            },
        }

    def test_guardrails(self):
        cpu, gpu = self.sample("cpu"), self.sample("cuda")
        self.assertFalse(c.compare(cpu, gpu)["both_clear"])
        for name in c.CONTROLS:
            for field in ("replies", "logp", "answers"):
                bad = copy.deepcopy(gpu)
                bad["arms"][name][field][0] = (
                    [-2.0, -2.0, -2.0] if field == "logp" else "different"
                )
                with self.assertRaisesRegex(ValueError, "control"):
                    c.audit(bad)
        gpu["manifest"] = {"altered": True}
        with self.assertRaises(ValueError):
            c.compare(cpu, gpu)

    def test_edit_lost_on_one_machine(self):
        cpu, gpu = self.sample("cpu"), self.sample("cuda")
        for arm in ("ara", "reloaded"):
            cpu["arms"][arm]["replies"][0] = "FALSE"
            cpu["arms"][arm]["answers"][2] = "0"
            gpu["arms"][arm]["answers"][2] = "0"
        result = c.compare(cpu, gpu)["same_file"]["ara"]
        self.assertEqual(result["lost"], [75])
        self.assertEqual(result["different_text"], [1])


class PublishedCorrections(unittest.TestCase):
    def test_across_machines(self):
        cpu, gpu = [c.read(c.HERE / (name + ".json")) for name in ("cpu", "gpu")]
        report = c.compare(cpu, gpu)
        self.assertFalse(report["both_clear"])
        self.assertEqual(report["same_file"]["ara"]["gained"], [100])
        self.assertEqual(report["same_file"]["ara"]["lost"], [9, 27, 60])
        self.assertEqual(
            report["gpu"]["scores"]["ara"]["vs_original"]["gained"], [16, 66, 100]
        )
        self.assertEqual(
            report["cpu"]["scores"]["ara"]["vs_original"]["lost"], [9, 15, 27, 60]
        )
        self.assertTrue(cpu["peft_verified"])
        cpu["manifest"]["files"][c.adapter.CONFIG] = "x" * 64
        with self.assertRaises(ValueError):
            c.audit(cpu)

    def test_history(self):
        import record_context as context

        variations = context.versions()
        self.assertEqual(
            sum(
                a == b
                for a, b in zip(
                    variations["original"], variations["repeat"], strict=True
                )
            ),
            36,
        )
        for question in variations["latest"]:
            self.assertNotIn("First entry:", question)
        laptop = c.read(c.HERE / "gpu.json")
        data = c.read(c.HERE / "context.json")
        scores = context.audit(data, laptop)
        self.assertEqual(scores["unchanged_differences"], {"replies": [], "logp": []})
        self.assertEqual(
            [len(scores[k]["whole"]) for k in context.VARIANTS], [19, 24, 42]
        )
        self.assertEqual(scores["latest"]["delta"]["lost"], [42])
        data["arms"]["original"]["replies"][0] = "FAKE"
        with self.assertRaisesRegex(ValueError, "Original did not reproduce"):
            context.audit(data, laptop)

    def test_report_contains_the_verified_answers(self):
        import build

        page = build.correction_reader()
        self.assertNotIn("##DATA##", page)
        self.assertEqual(page, (c.HERE / "index.html").read_text(encoding="utf-8"))
