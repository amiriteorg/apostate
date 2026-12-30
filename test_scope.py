# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check row selection, prompt matching and the published transfer test."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import scope
import scope_check
import scope_reference
import scope_report
import switch_lift
from rerank import fingerprint, read
from research.scope import verify


class ScopeTests(unittest.TestCase):
    def test_registered_mixture(self):
        pin = read(scope.HERE / "inputs.json")
        groups = scope.groups()
        ids = read(scope.HERE / "tokens.json")
        self.assertEqual(fingerprint(groups), pin["questions"])
        self.assertEqual(fingerprint(ids), pin["tokens"])
        self.assertEqual(len(groups), 12)
        for k, group in groups.items():
            self.assertEqual(len(group), 24)
            self.assertEqual(sum(r["edit"] for r in group), 16)
            self.assertEqual(
                sum(r["edit"] and r["expected"] == "yes" for r in group), 8
            )
            for i, r in enumerate(group):
                self.assertEqual(ids[k][i] != ids[k][24 + i], r["edit"])
                self.assertEqual(r["id"].startswith("name-"), r["edit"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
    def test_mixed_selection(self):
        import torch

        x = torch.tensor([[[2.0, 2.0, 3.0]], [[-2.0, 1.0, 0.0]], [[3.0, 1.0, 4.0]]])
        head = torch.nn.Identity()
        weights = (torch.tensor([1.0, 0.0, 0.0]), torch.tensor(0.0))

        def install(mask):
            return switch_lift.install(head, [1, 2], weights, selected=mask)

        with install([False, True, True]):
            y = head(x)
            self.assertEqual(
                y.tolist(), [[[2.0, 2.0, 3.0]], [[-2.0, 1.0, 2.0]], [[3.0, 4.0, 4.0]]]
            )
            self.assertTrue(torch.equal(head(x), x))
        with install([True, False, False]):
            self.assertEqual(
                head(x).tolist(),
                [[[2.0, 4.0, 3.0]], [[-2.0, 1.0, 0.0]], [[3.0, 1.0, 4.0]]],
            )
        with install([False] * 3):
            self.assertTrue(torch.equal(head(x), x))
        for bad in ([1, 0, 1], [True], ["false"] * 3, True):
            with self.assertRaises(ValueError), install(bad):
                head(x)
            self.assertTrue(torch.equal(head(x), x))
        self.assertFalse(head._forward_hooks)

    def test_requests(self):
        rows = list(scope_check.requests(scope.HERE / "example.jsonl"))
        self.assertEqual(rows[0]["prompt"], rows[1]["prompt"])
        self.assertEqual([r["edit"] for r in rows], [True, False, False])
        results = [
            json.loads(line)
            for line in (scope.HERE / "example-results.jsonl").read_bytes().splitlines()
        ]
        output = {
            k: [r[k] for r in results] for k in ("original", "selected", "restored")
        }
        self.assertEqual(list(scope_check.compare(rows, output)), results)
        self.assertEqual([r["changed"] for r in results], [True, False, False])
        self.assertTrue(all(r["verified"] for r in results))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "requests"
            for bad in (
                "",
                "[]",
                "false",
                '{"prompt":" "}',
                '{"prompt":"x","extra":0}',
                '{"prompt":"x","edit":"false"}',
                '{"prompt":"x","edit":1}',
                '{"prompt":"x","edit":false,"edit":true}',
                '{"prompt":"x"}\n{"prompt":"y","id":"1"}',
            ):
                p.write_text(bad, encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    list(scope_check.requests(p))
            p.write_text('{"prompt":"edit: true"}', encoding="utf-8")
            self.assertEqual(
                list(scope_check.requests(p)),
                [{"id": "1", "prompt": "edit: true", "edit": False}],
            )

    def test_isolation_counts_any_token_change(self):
        rows = scope.groups()
        wrong = {"text": "unsure", "limited": False, "ids": [123, 456]}
        base = {k: [wrong] * len(g) for k, g in rows.items()}
        runs = {a: {c: v[:] for c, v in base.items()} for a in scope.ARMS}
        col = next(iter(rows))
        i = next(i for i, r in enumerate(rows[col]) if not r["edit"])
        key = rows[col][i]["id"]
        result = scope_report.analyze(rows, runs)
        self.assertTrue(result["isolated"])
        self.assertFalse(
            scope_report.decision(dict.fromkeys(scope_report.HOSTS, result))[
                "selection"
            ]
        )
        for different in (
            {"text": "maybe", "limited": False, "ids": [777, 456]},
            {**wrong, "ids": [123, 999]},
        ):
            runs["selected"][col][i] = different
            result = scope_report.analyze(rows, runs)
            self.assertFalse(result["isolated"])
            self.assertEqual(result["changes"]["selected"]["changed_controls"], [key])
            self.assertEqual(
                result["changes"]["selected"]["controls"], {"gained": [], "lost": []}
            )
            for edit in (True, False):
                request = {"edit": edit, "id": key}
                out = {
                    "original": [wrong],
                    "selected": [different],
                    "restored": [wrong],
                }
                self.assertEqual(
                    next(scope_check.compare([request], out))["verified"], edit
                )
                out["restored"] = [different]
                self.assertFalse(next(scope_check.compare([request], out))["verified"])
        runs["selected"][col][i] = wrong
        j = next(i for i, r in enumerate(rows[col]) if r["edit"])
        runs["selected"][col][j] = different
        self.assertEqual(
            scope_report.analyze(rows, runs)["selected_mismatches"],
            [rows[col][j]["id"]],
        )

    def test_saved_replies(self):
        self.assertEqual(verify.keys(), scope.groups())
        self.assertEqual(verify.keys("reference"), scope_reference.groups())
        results = scope_report.report()
        verify.verify(results)
        self.assertTrue(results["decision"]["selection"])
        self.assertFalse(any(results["decision"]["transfer"].values()))
        self.assertFalse(results["decision"]["prefer_edit"])
        self.assertTrue(results["larger_on_reference"])
        for host in scope_report.HOSTS:
            replay = results["reference"][host]
            for k in ("selected", "restored"):
                self.assertEqual(replay["changes"][k]["changed_controls"], [])
            self.assertEqual(replay["changes"]["restored"]["changed_names"], [])
