# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check each paired prompt and every changed token."""

import unittest

import cross
import layout
from rerank import fingerprint, read


class LayoutTests(unittest.TestCase):
    def test_registered_changes(self):
        old = read(cross.HERE / "tokens.json")
        old["document-local"] = read(cross.scope.HERE / "tokens.json")
        old["lines-common"] = read(cross.reference.HERE / "tokens.json")
        pins = read(layout.HERE / "inputs.json")
        ids = read(layout.HERE / "tokens.json")
        for cell in layout.NEW:
            baseline = layout.baseline(cell)
            before = layout.groups(baseline)
            after = layout.groups(cell)
            self.assertEqual(len(after), 12 if baseline.startswith("lines") else 2)
            self.assertEqual(fingerprint(after), pins[cell]["questions"])
            self.assertEqual(fingerprint(ids[cell]), pins[cell]["tokens"])
            for col, group in after.items():
                self.assertEqual(len(group), 24)
                for i, row in enumerate(group):
                    source = before[col][i]
                    a, b = old[baseline][col][i], ids[cell][col][i]
                    if not source["edit"]:
                        self.assertEqual(source, row)
                        self.assertEqual(a, b)
                        continue
                    for k in ("id", "expected", "edit"):
                        self.assertEqual(source[k], row[k])
                    self.assertEqual(
                        source["prompt"].splitlines()[-1],
                        row["prompt"].splitlines()[-1],
                    )
                    if baseline.startswith("lines"):
                        self.assertEqual(
                            source["prompt"].split(), row["prompt"].split()
                        )
                        changes = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
                        self.assertEqual(
                            changes, [(198, 220 if cell.startswith("space") else 271)]
                        )
                    elif cell.startswith("note"):
                        self.assertEqual(len(a), len(b))
                        self.assertTrue(row["prompt"].startswith(layout.NOTE))
                    else:
                        self.assertEqual(len(a) - len(b), 23)
                        self.assertEqual(
                            source["prompt"], layout.TASK + " " + row["prompt"]
                        )

    def test_no_unknown_condition(self):
        for cell in ["lines", "space-wrong", "unknown-common"]:
            with self.assertRaises(ValueError):
                layout.groups(cell)
