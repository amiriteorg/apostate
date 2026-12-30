# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for crossing the document and question without changing the target."""

import tempfile
import unittest
from pathlib import Path

import cross
from rerank import fingerprint, read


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
