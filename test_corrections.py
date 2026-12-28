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
            "manifest": {},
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
