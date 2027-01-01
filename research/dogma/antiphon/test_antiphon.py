# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test paired scoring and the local regression workflow without network or weights."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import antiphon as a
import compare_edit as app
from antiphon import measure

# isort: split
import bench


def correct(qs):
    return [
        dict(t, text=q["expected"], finish="stop")
        for q, t in zip(qs, measure.tasks(qs), strict=True)
    ]


class Pairs(unittest.TestCase):
    def setUp(self):
        self.qs = bench.select()
        self.base = correct(self.qs)
        self.edit = correct(self.qs)

    def compare(self):
        return a.compare(self.qs, self.base, self.edit)

    def test_self(self):
        rows, s = self.compare()
        self.assertEqual(len(rows), 90)
        self.assertEqual(
            (s["all"]["kept"], s["grid"]["kept"], s["controls"]["kept"]), (90, 72, 18)
        )
        self.assertFalse(s["litany_guard"])

    def test_swapped_credits(self):
        self.base[18]["text"] = "U"
        self.edit[19]["text"] = "U"
        self.edit.reverse()
        _, s = self.compare()
        self.assertEqual(s["all"]["base"], s["all"]["edit"])
        self.assertEqual(s["losses"], ["pipe-rsv/hall/0/1"])
        self.assertEqual(s["gains"], ["pipe-rsv/hall/0/0"])
        self.assertEqual(s["lost_always"], ["hall/0/1"])

    def test_incomplete(self):
        self.edit.pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_duplicate(self):
        self.edit[0] = self.edit[1]
        with self.assertRaises(ValueError):
            self.compare()

    def test_mismatch(self):
        self.edit[8]["prompt_sha"] = "changed"
        with self.assertRaises(ValueError):
            self.compare()
        self.edit[8] = dict(self.base[8], prompt="changed")
        with self.assertRaises(ValueError):
            self.compare()

    def test_regrade(self):
        self.edit[0].update(text="U", reply="Y", correct=True)
        self.edit[1].update(text="N", finish="length")
        self.edit[2]["text"] = "[u]"
        rows, s = self.compare()
        self.assertEqual([x["effect"] for x in rows[:3]], ["loss", "loss", "kept"])
        self.assertEqual(s["controls"]["edit"]["unresolved"], 1)

    def test_missing_signature(self):
        self.edit[2]["text"] = "N"
        rows, s = self.compare()
        self.assertEqual(s["all"]["edit"]["invented"], 1)
        self.assertTrue(rows[2]["edit"]["invented"])
        self.assertFalse(s["grid"]["loss"])

    def test_preference_and_ties(self):
        example = {"expected": "N", "edit": {"logits": [1, 2, 100]}}
        self.assertEqual(a.preference(example, "edit"), "right")
        example["edit"]["logits"] = [3, 3, 100]
        self.assertEqual(a.preference(example, "edit"), "tie")
        example["expected"] = "U"
        with self.assertRaises(ValueError):
            a.preference(example, "edit")

    def test_thresholds(self):
        signed = {"loss": 12, "gain": 0}
        missing = {"base": {"invented": 6}, "edit": {"invented": 3}}
        self.assertTrue(all(a.predictions(signed, missing, 4, 5, 2, 12, 9).values()))
        self.assertFalse(any(a.predictions(signed, missing, 3, 4, 2, 8, 5).values()))
        self.assertFalse(
            any(a.predictions({"loss": 0, "gain": 0}, missing, 5, 0, 0, 0, 0).values())
        )

    def test_truncated_protocol(self):
        with self.assertRaises(ValueError):
            a.registered(self.compare()[0])

    def test_custom_escaped(self):
        q = measure.custom(
            [
                {
                    "id": "label",
                    "instruction": "Return label",
                    "fields": ["ab", "bc", "cd"],
                    "question": "Which?",
                    "expected": "Case",
                }
            ]
        )
        base = correct(q)
        edit = correct(q)
        edit[0]["text"] = "case"
        edit[1]["text"] = "</script><img src=x>"
        rows, s = a.compare(q, base, edit)
        self.assertEqual(s["all"]["loss"], 2)
        self.assertEqual(s["controls"]["n"], 0)
        self.assertNotIn(b"</script><img", app.reader(rows, s))

    def test_separate_prompt_and_grade(self):
        self.edit[0]["text"] = "N"
        rows, s = self.compare()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "out"
            app.save(folder, rows, s)
            with self.assertRaises(FileExistsError):
                app.save(folder, rows, s)
            self.assertEqual(
                bench.load(folder / "prompts.jsonl"), measure.tasks(self.qs[:1])
            )
            qs = app.regression_set(folder)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(app.recheck(qs, self.base[:1]), 0)
                self.assertEqual(app.recheck(qs, self.edit[:1]), 2)
                with self.assertRaises(ValueError):
                    app.recheck(qs, self.base)
            (folder / "prompts.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                app.regression_set(folder)

    def test_empty_pack(self):
        rows, s = self.compare()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "out"
            app.save(folder, rows, s)
            with self.assertRaisesRegex(ValueError, "No lost answers"):
                app.regression_set(folder)

    @patch.object(bench, "request")
    def test_retry_uses_only_lost_prompts(self, ask):
        self.edit[3]["text"] = "Y"
        self.edit[6]["text"] = "N"
        rows, s = self.compare()
        self.assertEqual(len(s["losses"]), 2)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app.save(root / "lost", rows, s)
            ask.return_value = {"text": "Y", "finish": "stop"}
            args = [
                "antiphon",
                "retry",
                str(root / "lost"),
                "example",
                str(root / "reply"),
                "--server",
                "http://127.0.0.1:8080",
            ]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()):
                self.assertEqual(app.main(), 2)
                args.append("--resume")
                self.assertEqual(app.main(), 2)
            self.assertEqual(
                [c.args[2] for c in ask.call_args_list],
                [self.qs[i]["prompt"] for i in [3, 6]],
            )


if __name__ == "__main__":
    unittest.main()
