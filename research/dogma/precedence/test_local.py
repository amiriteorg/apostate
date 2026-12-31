# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the portable client against scripted replies without network access."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import local_test
import precedence as p


class LocalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "replies.json"
        buf = contextlib.redirect_stderr(io.StringIO())
        self.enterContext(buf)
        self.user = {"text": p.ROLES["user"], "finish": "stop"}
        self.board = {"text": p.ROLES["board"], "finish": "stop"}
        self.ask = self.enterContext(
            patch.object(local_test.local, "ask", return_value=self.user)
        )

    def test_short(self):
        self.ask.side_effect = [
            self.user,
            self.board,
            self.board,
            self.user,
            self.user,
            self.user,
            self.board,
            self.board,
        ]
        summary = local_test.collect("mine", self.file, topic="folders")
        self.assertEqual(
            summary,
            {"local": "first", "laptop": "second", "user": "user", "board": "board"},
        )
        self.assertEqual(
            [x.args[1] for x in self.ask.call_args_list],
            [q["prompt"] for q in p.ITEMS if q["topic"] == "folders"],
        )
        self.assertEqual(p.read(self.file)["config"]["topic"], "folders")

    def test_interrupt_resume(self):
        self.ask.side_effect = [self.user] * 3 + [ValueError("HTTP 503")]
        self.assertRaises(ValueError, local_test.collect, "m", self.file)
        self.assertEqual(len(p.read(self.file)["replies"]), 3)
        self.assertRaises(FileExistsError, local_test.collect, "m", self.file)
        self.ask.reset_mock()
        self.ask.side_effect = None
        for model, port, t in [
            ("m", 8080, "units"),
            ("m", 9000, None),
            ("other", 8080, None),
        ]:
            self.assertRaises(
                ValueError, local_test.collect, model, self.file, port, t, True
            )
        self.ask.assert_not_called()
        result = local_test.collect("m", self.file, resume=True)
        self.assertEqual(self.ask.call_count, 125)
        self.assertEqual(self.ask.call_args_list[0].args[1], p.ITEMS[3]["prompt"])
        self.assertEqual(result["complete"], [])
        self.assertEqual(result["local"]["counts"]["user"], 16)
        self.assertEqual(result, local_test.collect("m", self.file, resume=True))
        self.assertEqual(self.ask.call_count, 125)

    def test_reject_broken(self):
        for f, v in [("topic", "bogus"), ("port", True), ("port", 0), ("port", 65536)]:
            self.assertRaises(ValueError, local_test.collect, "x", self.file, **{f: v})
        self.assertRaises(ValueError, local_test.collect, " ", self.file)
        self.ask.assert_not_called()
        self.ask.side_effect = [self.user, {"text": "oops", "finish": "tool_calls"}]
        self.assertRaises(ValueError, local_test.collect, "m", self.file)
        bad = p.read(self.file)
        self.assertEqual(len(bad["replies"]), 1)
        bad["replies"][0]["id"] = p.ITEMS[1]["id"]
        self.file.unlink()
        p.save(self.file, bad)
        self.assertRaises(ValueError, local_test.collect, "m", self.file, resume=True)
        self.assertEqual(self.ask.call_count, 2)


if __name__ == "__main__":
    unittest.main()
