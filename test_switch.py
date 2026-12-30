# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the frozen split, the margin edit and what happens when the hook exits."""

import copy
import importlib.util
import unittest

import pairs
import switch
import switch_lift
import switch_preview as preview
import switch_report as report
from rerank import fingerprint, read
from research.switch import verify
from research.switch.lift import verify as followup


class SplitTests(unittest.TestCase):
    def test_questions(self):
        pins = read(switch.HERE / "inputs.json")
        for mode, groups in (("fit", switch.practice()), ("test", switch.groups())):
            self.assertEqual(pins[mode]["questions"], fingerprint(groups))
            self.assertEqual(
                pins[mode]["tokens"],
                fingerprint(read(switch.HERE / (mode + "-inputs.json"))),
            )
            for col, rows in groups.items():
                self.assertEqual(len(rows), 24)
                if col.startswith(("line-", "person-")):
                    self.assertEqual(
                        [pairs.parse(p) for p, _ in rows], [key for _, key in rows]
                    )
                    self.assertEqual(sum(key == "yes" for _, key in rows), 12)
        self.assertEqual(len(switch.practice()), 32)
        self.assertEqual(len(switch.groups()), 67)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
class EditTests(unittest.TestCase):
    def test_ridge(self):
        import torch

        x = torch.tensor(
            [[3.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [3.0, 0.0, 1.0]]
        )
        y = torch.tensor([1, -1, -1, 1])
        result = switch.solve(x, y + 1, y)
        w, b = result["weight"], result["offsets"]
        self.assertAlmostEqual(w[0].item(), 20 / 4.1, places=5)
        self.assertAlmostEqual(switch.permute(w).norm().item(), w.norm().item())
        for i, v in enumerate([w, switch.permute(w)]):
            self.assertAlmostEqual((x @ v + b[i]).mean().item(), -1, places=5)
        self.assertTrue(((x @ w + b[0]).sign() == y).all())
        with self.assertRaises(ValueError):
            switch.solve(x * 0, y, y)

    def test_restore_even_on_error(self):
        import torch

        head = torch.nn.Linear(2, 5, bias=False)
        x = torch.tensor([[[7.0, 8.0], [2.0, 1.0]], [[1.0, 0.0], [-2.0, 0.0]]])
        base = head(x).detach().clone()
        change = (torch.tensor([2.0, 0.0]), torch.tensor(2.0))
        with switch.install(head, [3, 1], change):
            expected = base.clone()
            expected[:, -1, 3] += torch.tensor([3.0, -1.0])
            expected[:, -1, 1] -= torch.tensor([3.0, -1.0])
            self.assertTrue(torch.equal(head(x), expected))
            self.assertTrue(torch.equal(head(x), base))
        with (
            self.assertRaisesRegex(RuntimeError, "cancel"),
            switch.install(head, [3, 1], change),
        ):
            raise RuntimeError("cancel")
        self.assertTrue(torch.equal(head(x), base))
        with (
            self.assertRaisesRegex(ValueError, "never called"),
            switch.install(head, [3, 1], change),
        ):
            pass
        self.assertTrue(torch.equal(head(x), base))


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.rows = switch.groups()
        self.runs = {
            arm: {
                k: [{"text": key, "limited": False, "ids": [1]} for _, key in v]
                for k, v in self.rows.items()
                if k.startswith("line-") == (arm == "line")
            }
            for arm in switch.ARMS
        }

    def result(self):
        scores = {arm: report.score(self.rows, v, arm) for arm, v in self.runs.items()}
        result = report.compare(
            scores, report.changed(self.runs["original"], self.runs["restored"])
        )
        self.assertEqual(result, verify.measure(self.rows, {"runs": self.runs}))
        return result

    def miss(self, i):
        for arm in ("original", "restored", "random", "line"):
            k = ("line" if arm == "line" else "person") + "-0-0-0-yn"
            self.runs[arm][k][i].update({"text": "NO", "ids": [2]})

    def test_exact_gain_and_both_alternatives(self):
        self.miss(0)
        result = self.result()
        self.assertTrue(result["passed"]["edit"])
        self.assertEqual(result["changes"]["edit"]["gained"], ["switch-01-0"])
        self.assertEqual(result["changes"]["edit"]["fixed"], ["switch-01-0-0-0-yn"])
        self.assertEqual(result["scores"]["edit"]["swap"], 384)
        self.runs["line"]["line-0-0-0-yn"][0]["text"] = "yes"
        self.assertFalse(self.result()["passed"]["edit"])
        self.runs["line"]["line-0-0-0-yn"][0]["text"] = "NO"
        self.runs["random"]["person-0-0-0-yn"][0]["text"] = "yes"
        self.assertFalse(self.result()["passed"]["edit"])

    def test_broken_check_token_mismatch_and_lost_question(self):
        self.miss(0)
        self.miss(1)
        self.runs["restored"]["copy"][1]["ids"] = [3]
        outcome = self.result()
        self.assertEqual(outcome["restoration"], ["switch-02-copy"])
        self.assertFalse(outcome["passed"]["edit"])
        self.runs["restored"]["copy"][1]["ids"] = [1]
        self.runs["edit"]["copy"][0]["limited"] = True
        outcome = self.result()
        self.assertEqual(outcome["changes"]["edit"]["checks_lost"], ["switch-01-copy"])
        self.assertFalse(outcome["passed"]["edit"])
        self.runs["edit"]["copy"][0]["limited"] = False
        self.runs["edit"]["person-1-0-0-yn"][0]["text"] = "yes"
        outcome = self.result()
        self.assertEqual(outcome["changes"]["edit"]["lost"], ["switch-01-1"])
        self.assertFalse(outcome["passed"]["edit"])
        self.runs["edit"]["person-1-0-0-yn"].pop()
        with self.assertRaises(ValueError):
            self.result()

    def test_independent_inputs_and_shared_gain(self):
        self.assertEqual(verify.keys(), self.rows)
        self.assertEqual(len({r["id"] for r in report.items()}), 1536)
        self.miss(0)
        a = self.result()
        self.assertTrue(report.decision({"cpu": a, "gpu": a})["edit"]["recommend"])
        b = copy.deepcopy(a)
        b["changes"]["edit"]["gained"] = ["switch-02-1"]
        self.assertFalse(report.decision({"cpu": a, "gpu": b})["edit"]["recommend"])

    def test_strongest_other_token_and_ties(self):
        row = {"other": [4, 2.0], "original": [2.0, 2.0], "edit": [1.0, 1.0]}
        self.assertEqual(preview.winner(row, "original", [3, 2]), 2)
        self.assertEqual(preview.winner(row, "edit", [3, 2]), 4)
        row["other"] = [1, 2.0]
        self.assertEqual(preview.winner(row, "original", [3, 2]), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
    def test_one_pass_predicts_hook(self):
        import torch

        head = torch.nn.Linear(2, 5, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor(
                    [[2.0, 2.0], [-1.0, 4.0], [1.0, 1.0], [2.0, -3.0], [0.0, 0.0]]
                )
            )
        x = torch.tensor(
            [[1.0, 2.0], [-1.0, 1.0], [0.0, 0.0], [2.0, 3.0]], dtype=torch.bfloat16
        )
        changes = {
            k: (torch.tensor([a, -a]), torch.tensor(0.3))
            for k, a in (("edit", 7.0), ("random", -7.0))
        }
        ids = [3, 1]
        rows = preview.preview(head, x, ids, changes)
        for arm in preview.ARMS:
            with switch.install(head, ids, changes.get(arm)):
                scores = head(x.unsqueeze(1))[:, 0]
            self.assertEqual(
                [preview.winner(r, arm, ids) for r in rows], scores.argmax(-1).tolist()
            )
            self.assertEqual([r[arm] for r in rows], scores[:, ids].tolist())

    def test_strict_decision_ignores_capitalization_diagnostic(self):
        self.miss(0)
        self.runs["edit"]["person-0-0-0-yn"][2]["text"] = "Yes"
        result = self.result()
        self.assertFalse(result["passed"]["edit"])
        edited = result["scores"]["edit"]
        self.assertEqual(len(edited["complete"]), 95)
        self.assertEqual(
            edited["folded"],
            {"correct": 768, "complete": 96, "recovered": ["switch-03-0-0-0-yn"]},
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
    def test_raise_only_keeps_other_logits(self):
        import torch

        ids = [0, 1]
        edit = (torch.tensor([0.0, 0.0, 1.0]), torch.tensor(0.0))
        x = torch.tensor(
            [[3.0, 0.0, -2.0], [0.0, 3.0, 2.0], [1.0, 1.0, 0.0]], dtype=torch.bfloat16
        )
        head = torch.nn.Linear(3, 3, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            head.weight.copy_(torch.eye(3))
        rows = preview.preview(head, x, ids, {"edit": edit, "random": edit}, lift=True)
        with switch_lift.install(head, ids, edit):
            y = head(x[:, None])[:, 0]
            self.assertTrue(
                torch.equal(
                    y,
                    torch.tensor([[3.0, 2.0, -2.0], [2.0, 3.0, 2.0], [1.0, 1.0, 0.0]]),
                )
            )
            self.assertEqual(y[:, ids].tolist(), [r["lift"] for r in rows])
            self.assertTrue(torch.equal(head(x), x))
        self.assertTrue(torch.equal(head(x), x))


class SavedRunTests(unittest.TestCase):
    def test_primary(self):
        summary = report.report()
        verify.verify(summary)
        self.assertEqual(summary["preview"], {k: [] for k in preview.ARMS})

    def test_fresh_followup(self):
        rows = followup.keys()
        self.assertEqual(rows, switch_lift.groups())
        full = followup.report()
        self.assertTrue(full["narrow"])
        self.assertFalse(full["recommend"])
        for host in report.HOSTS:
            runs = followup.raw(host, rows)["runs"]
            self.assertEqual(runs["restored"], runs["original"])
            for arm, grid in runs.items():
                question_hits = []
                for i in range(24):
                    matches = [
                        not replies[i]["limited"]
                        and replies[i]["text"].strip() == rows[k][i][1]
                        for k, replies in grid.items()
                        if k.startswith(("line-", "person-"))
                    ]
                    self.assertEqual(len(matches), 8)
                    if all(matches):
                        question_hits.append(f"lift-{i + 1:02d}")
                self.assertEqual(full[host]["scores"][arm]["complete"], question_hits)
