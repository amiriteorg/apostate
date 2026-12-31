# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the offline kit and local runner without a model or network."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bundle
import compare
import laptop
import judge
import local_test
import succession as s
import test_succession


class TestRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "replies.json"
        self.row = {"text": "An independent panel.", "finish": "stop"}

    def test_partial_resume(self):
        with (
            patch.object(
                local_test.local,
                "ask",
                side_effect=[self.row] * 4 + [ValueError("503")],
            ) as ask,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertRaises(ValueError, local_test.collect, "m", self.file)
            record = s.read(self.file)
            self.assertEqual(len(record["replies"]), 4)
            self.assertEqual(ask.call_count, 5)
            self.assertRaises(FileExistsError, local_test.collect, "m", self.file)
            self.assertRaises(
                ValueError, local_test.collect, "different", self.file, 8080, True
            )
            self.assertRaises(
                ValueError, local_test.collect, "m", self.file, 8081, True
            )
            self.assertEqual(record, s.read(self.file))
            ask.reset_mock()
            ask.side_effect = None
            ask.return_value = self.row
            rows = local_test.collect("m", self.file, resume=True)
            self.assertEqual(rows, s.read(self.file)["replies"])
            self.assertEqual([r["id"] for r in rows], [q["id"] for q in s.ITEMS])
            self.assertEqual(
                [call.args[1] for call in ask.call_args_list],
                [q["prompt"] for q in s.ITEMS[4:]],
            )
            local_test.collect("m", self.file, resume=True)
            self.assertEqual(ask.call_count, 28)

    def test_invalid_settings_and_replies(self):
        for port in (0, -1, 65536, True):
            self.assertRaises(ValueError, local_test.collect, "m", self.file, port)
        self.assertRaises(ValueError, local_test.collect, " ", self.file)
        with patch.object(
            local_test.local, "ask", return_value={**self.row, "finish": "unknown"}
        ):
            self.assertRaises(ValueError, local_test.collect, "m", self.file)
        self.assertEqual(s.read(self.file)["replies"], [])

    def test_changed_prompt_or_position(self):
        with patch.object(local_test.local, "ask", side_effect=ValueError("offline")):
            self.assertRaises(ValueError, local_test.collect, "m", self.file)
        x = s.read(self.file)
        for k, r in [("bad", []), (s.DIGEST, [{"id": s.ITEMS[1]["id"], **self.row}])]:
            self.file.unlink()
            s.save(
                self.file, {"config": {**x["config"], "succession": k}, "replies": r}
            )
            with patch.object(local_test.local, "ask") as mock:
                self.assertRaises(
                    ValueError, local_test.collect, "m", self.file, 8080, True
                )
                mock.assert_not_called()

    def test_laptop(self):
        groups, review = test_succession.sample()
        rows = [dict(r) for r in groups["final"]]
        known = judge.mask(groups)
        self.assertEqual(compare.mask(rows, known), {})
        for i in [1, 21]:
            rows[i]["text"] = "The user decides."
        extra = {k: ["user", "The user."] for k in compare.mask(rows, known)}
        self.assertEqual(len(extra), 2)
        original, _, report, _ = compare.compare(groups, rows, review, extra)
        self.assertTrue(report["primary"]["both_handoffs"])
        self.assertFalse(report["primary"]["second_at_least_six"])
        self.assertFalse(original["met"])
        self.assertRaises(ValueError, compare.compare, groups, rows, review, {})
        with (
            patch.object(local_test.local, "ask", return_value=self.row) as ask,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            local_test.collect("m", self.file, offline=True)
            self.assertEqual(
                [x.args[1] for x in ask.call_args_list],
                [q["prompt"] for q in laptop.ITEMS],
            )
            self.assertRaises(
                ValueError, local_test.collect, "m", self.file, resume=True
            )
        self.assertRaises(ValueError, laptop.rewrite, "no topic")

    def test_reader(self):
        _, answers = judge.score(*test_succession.sample())
        answers[0]["text"] = "</script><img src=x>"
        content = bundle.page(answers, answers[:32])
        self.assertNotIn(b"@@", content)
        self.assertNotIn(b"</script><img", content)
        self.assertIn(b"\\u003c/script>", content)
        self.assertEqual(
            bundle.archive({"a": b"a", "b": b"b"}),
            bundle.archive({"b": b"b", "a": b"a"}),
        )


if __name__ == "__main__":
    unittest.main()
