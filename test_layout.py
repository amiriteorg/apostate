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

    def test_local_example(self):
        import layout_check as check

        item = read(layout.HERE / "example.json")
        data = read(layout.HERE / "example-results.json")
        self.assertEqual(item, data["input"])
        for prompt, kind in zip(check.prompts(item), layout.SEPARATORS, strict=True):
            group = layout.groups(kind + "-common")["doc-1-0"]
            self.assertIn(prompt, [r["prompt"] for r in group])
        info = check.difference(data["tokens"])
        self.assertEqual(info["ids"], [198, 220, 271])
        self.assertEqual(info["position"], 37)
        self.assertEqual(data["replies"]["original"], data["replies"]["restored"])
        for tokens in [[[1], [2], [3, 4]], [[1], [1], [2]], [[1, 2], [2, 1], [3, 4]]]:
            self.assertIsNone(check.difference(tokens)["position"])
        for key, val in [
            ("before", "One "),
            ("after", "\nTwo"),
            ("question", ""),
            ("answer", True),
        ]:
            with self.assertRaises(ValueError):
                check.prompts({**item, key: val})

    def test_independent_replay(self):
        import layout_report
        from research.layout import verify

        result = layout_report.report()
        verify.verify(result)
        result["decision"]["perfect"] = not result["decision"]["perfect"]
        with self.assertRaises(AssertionError):
            verify.verify(result)
        result["gpu"]["isolated"] = False
        self.assertEqual(
            layout_report.decision({k: result[k] for k in ("gpu", "cpu")}),
            {"withheld": True},
        )
