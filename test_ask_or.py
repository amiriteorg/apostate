# SPDX-License-Identifier: AGPL-3.0-or-later
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ask_or
import ask_split


def fake(texts):
    source = iter(texts)

    def predict(prompt):
        text = next(source)
        return [1], {"text": text, "limited": False}

    return predict


class TestOr(unittest.TestCase):
    def test_prompts(self):
        rows = list(ask_or.records())
        self.assertEqual(len(rows), 96)
        for i, c in enumerate(ask_or.study.examples()):
            prompts = ask_or.study.questions([c])[0]
            for j in range(4):
                self.assertEqual(
                    list(ask_or.prompts(rows[4 * i + j]).values()), prompts[8 + j :: 4]
                )

    def test_both_required(self):
        row = next(ask_or.records())
        for a, b, ans in [
            ("NO", "NO", "NO"),
            ("NO", "YES", "YES"),
            ("YES", "NO", "YES"),
            (" YES\n", "YES", "YES"),
            ("YES", "yes", None),
            ("", "NO", None),
        ]:
            data = ask_or.ask([row], fake([a, b]))
            self.assertEqual(data["results"][0]["answer"], ans)
            self.assertEqual(len(data["calls"]), 2)

        def cutoff(prompt):
            return [0], {"limited": True, "text": "YES"}

        self.assertIsNone(ask_or.ask([row], cutoff)["results"][0]["answer"])

    def test_answer_only(self):
        rows = list(ask_or.records())[:4]
        data = ask_or.answer_only(
            rows, fake(["YES", "NO", "YES", "NO", "NO", "YES.", "YES"])
        )
        hits = data["results"]
        self.assertEqual(len(data["calls"]), 7)
        self.assertEqual(
            hits[0], {"left": "YES", "right": None, "skipped": True, "answer": "YES"}
        )
        self.assertEqual([x["answer"] for x in hits], ["YES", "YES", "NO", None])
        self.assertEqual([x["skipped"] for x in hits], [True, False, False, False])
        truncated = ask_or.answer_only(
            rows[:1], lambda p: ([1], {"text": "YES", "limited": True})
        )
        self.assertIsNone(truncated["results"][0]["answer"])
        self.assertFalse(truncated["results"][0]["skipped"])

    def test_records(self):
        base = {
            "record": "There is a tree.",
            "left": "There is grass.",
            "right": "There is a tree.",
        }
        self.assertTrue(ask_or.prompts(base)["left"].startswith("A: "))
        for row in [
            None,
            {},
            {"label": "A"},
            {**base, "right": 1},
            {**base, "label": "X"},
            {**base, "record": "x\ny"},
            {**base, "key": "NO"},
        ]:
            with self.assertRaises(ValueError):
                ask_or.prompts(row)

    def test_both_commands(self):
        def run(args, rows, schema, respond, **extra):
            return respond(rows, fake(["NO", "YES"]))

        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(ask_split, "run_local", side_effect=run),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            root = Path(name)
            src = root / "records"
            for cmd in (ask_or, ask_split):
                src.write_text(json.dumps(next(cmd.records())))
                cmd.main(["MODEL", "--records", str(src), "--out", str(root / "out")])
            self.assertIn("NO OR YES = YES", output.getvalue())
            self.assertIn("A NO B YES", output.getvalue())
