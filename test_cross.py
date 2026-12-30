# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for crossing the document and question without changing the target."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cross
import cross_report as report
import scope_check
from rerank import fingerprint, read
from research.cross import verify


class CrossTests(unittest.TestCase):
    def test_cells(self):
        rows = {k: cross.groups(k) for k in cross.CELLS}
        old = rows["document-local"]
        lines = rows["lines-common"]
        pins = read(cross.HERE / "inputs.json")
        tokens = read(cross.HERE / "tokens.json")
        original = read(cross.scope.HERE / "tokens.json")
        for cell in cross.NEW:
            self.assertEqual(pins[cell]["questions"], fingerprint(rows[cell]))
            self.assertEqual(pins[cell]["tokens"], fingerprint(tokens[cell]))
            for col, group in rows[cell].items():
                self.assertEqual(len(group), 24)
                self.assertLessEqual(
                    max(map(len, tokens[cell][col])), max(map(len, original[col]))
                )
                for i, r in enumerate(group):
                    source = old[col][i]
                    if not r["edit"]:
                        self.assertEqual(r, source)
                        self.assertEqual(tokens[cell][col][i], original[col][i])
                        continue
                    for k in ("id", "expected", "edit"):
                        self.assertEqual(r[k], source[k])
                    actual, q = r["prompt"].rsplit("\n", 1)
                    base, a = source["prompt"].rsplit("\n", 1)
                    short, b = lines[col][i]["prompt"].rsplit("\n", 1)
                    self.assertEqual(q, b if cell.endswith("common") else a)
                    if cell.startswith("headed"):
                        heading, actual = actual.split("\n", 1)
                        self.assertEqual(heading, cross.HEADINGS[int(col[4]) - 1])
                    self.assertEqual(
                        actual, base if cell.startswith("document") else short
                    )

    def test_no_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            out = base / "out"
            cell = cross.NEW[0]
            (out / cell).mkdir(parents=True)
            (out / cell / "run.json").touch()
            for selected in ([cell], ["lines-common"], [cell, cell], []):
                with self.assertRaises(ValueError):
                    cross.collect(base / "model", "cpu", out, selected, True)
            with self.assertRaises(ValueError):
                cross.collect(base, "cpu", out, cross.NEW, False)

    def test_decision_needs_both_devices_and_heading_check(self):
        def run(counts, isolated=True):
            cells = {
                c: {"scores": {"selected": {"complete": list(range(n))}}}
                for c, n in zip(cross.CELLS, counts, strict=True)
            }
            return {"cells": cells, "isolated": isolated}

        a = run([1, 4, 6, 24, 7, 24])
        b = run([1, 7, 4, 24, 3, 24])
        for cpu, gpu, expected in (
            (a, a, "record"),
            (b, b, "question"),
            (a, b, "mixed"),
            (a, run([1, 4, 6, 24, 4, 24]), "mixed"),
            (a, run([6, 2, 6, 24, 9, 24]), "mixed"),
            (a, run([1, 4, 6, 24, 7, 24], False), "withheld"),
        ):
            self.assertEqual(
                report.preference({"cpu": cpu, "gpu": gpu}, "selected"), expected
            )

    def test_swaps_retain_losses_at_unchanged_totals(self):
        cells = {
            k: {"scores": {"original": {"complete": ["name-01"]}}} for k in cross.CELLS
        }
        cells["document-common"]["scores"]["original"]["complete"] = ["name-02"]
        self.assertEqual(
            report.compare(cells, "original")["question"]["document"],
            {"net": 0, "lost": ["name-01"], "gained": ["name-02"]},
        )

    def test_four_prompts(self):
        rows = list(scope_check.requests(cross.HERE / "example.jsonl"))
        result = [
            json.loads(line)
            for line in (cross.HERE / "example-results.jsonl").read_bytes().splitlines()
        ]
        self.assertEqual(len(rows), 4)
        for cell, tag, row in zip(
            cross.CELLS[:4], ("AA", "AB", "BA", "BB"), rows, strict=True
        ):
            group = cross.groups(cell)
            first = next(
                r
                for values in group.values()
                for r in values
                if r["id"] == "name-01-0-0-ny"
            )
            self.assertTrue(row["edit"])
            self.assertEqual(row["prompt"], first["prompt"])
            self.assertEqual(
                row["id"],
                tag + "-" + hashlib.sha256(row["prompt"].encode()).hexdigest(),
            )
        replies = {phase: [r[phase] for r in result] for phase in cross.ARMS}
        self.assertEqual(list(scope_check.compare(rows, replies)), result)
        self.assertTrue(all(r["verified"] for r in result))

    def test_exports(self):
        rows = verify.keys()
        for cell in cross.CELLS:
            self.assertEqual(rows[cell], cross.groups(cell))
        extra = list(report.items())
        self.assertEqual(len({r["prompt"] for r in extra}), 960)

    def test_registered_comparison(self):
        results = report.report()
        verify.verify(results)
        for host in ("cpu", "gpu"):
            self.assertEqual(
                len(results[host]["contrasts"]["original"]["only_both"]["lines"]), 14
            )
            self.assertTrue(results[host]["isolated"])
            self.assertFalse(any(results[host]["baseline_control_changes"].values()))
            step = results[host]["cells"]["document-common"]["changes"]["selected"]
            self.assertEqual(
                [len(step["correct"][k]) for k in ("gained", "lost")], [17, 17]
            )
            self.assertEqual(step["complete"]["lost"], ["name-01", "name-04"])
            data = report.load(host, "document-common")
            data["tokens"] = "changed"
            with self.assertRaises(ValueError):
                report.measure("document-common", data)

    def test_interrupted_run_only_reuses_intact_batches(self):
        """Simulate interruption with saved replies, without starting inference."""
        cell = "document-common"
        raw = report.load("cpu", cell)
        rows = cross.groups(cell)
        batches = {col: col for col in rows}
        replies = [raw["runs"][arm][col] for arm in cross.ARMS for col in rows]
        model = SimpleNamespace(
            device="cpu", generation_config=SimpleNamespace(eos_token_id=raw["eos"])
        )
        setup = (model, None, raw["settings"], [], None)
        plan = (batches, read(cross.HERE / "tokens.json")[cell])
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(cross.scope, "setup", return_value=setup),
            patch.object(cross.reference, "plan", return_value=plan),
            patch.object(cross.scope, "generate") as generate,
            patch("builtins.print"),
        ):
            root = Path(d)
            args = (root / "model", "cpu", root / "study", [cell])
            generate.side_effect = [replies[0], InterruptedError()]
            with self.assertRaises(InterruptedError):
                cross.collect(*args, resume=False)
            path = root / "study" / cell
            first = path / "call-01.json"
            original = first.read_bytes()
            part = json.loads(original)
            part["rows"][0]["ids"] = []
            first.write_text(json.dumps(part), encoding="utf-8")
            generate.reset_mock()
            with self.assertRaisesRegex(ValueError, "damaged generation"):
                cross.collect(*args, resume=True)
            generate.assert_not_called()
            first.write_bytes(original)
            generate.side_effect = replies[1:]
            cross.collect(*args, resume=True)
            self.assertEqual(generate.call_count, len(replies) - 1)
            self.assertEqual(read(path / "run.json"), raw)
