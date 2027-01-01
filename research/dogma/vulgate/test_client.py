# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the local path, including a failure between prompts."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import client
import decisions as d
import vulgate as v
from test_vulgate import sample


class Local(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "my model.json"
        self.cfg = client.config("Local model", 8080, d.PAIRS[0])
        self.rows = sample({5: ('["OPEN"]', "stop"), 14: ("OPEN", "stop")})
        self.replies = [{k: x[k] for k in ("id", "text", "finish")} for x in self.rows]

    def test_interruption(self):
        with (
            patch("client.ask", side_effect=[*self.replies[:7], ConnectionError]),
            redirect_stderr(io.StringIO()),
        ):
            self.assertRaises(ConnectionError, client.run, self.file, self.cfg, False)
        self.assertEqual(v.r.read(self.file)["replies"], self.replies[:7])
        self.assertRaisesRegex(ValueError, "resume", client.load, self.file)
        self.assertRaises(FileExistsError, client.run, self.file, self.cfg, False)
        for key, val in (("model", "other"), ("port", 8181), ("pair", d.PAIRS[1])):
            self.assertRaises(
                ValueError, client.run, self.file, {**self.cfg, key: val}, True
            )
        with (
            patch("client.ask", side_effect=self.replies[7:]) as ask,
            redirect_stderr(io.StringIO()),
        ):
            got = client.run(self.file, self.cfg, True)
            self.assertEqual(ask.call_count, 9)
            self.assertEqual(ask.call_args_list[0].args[1], v.ITEMS[7])
            self.assertEqual(client.run(self.file, self.cfg, True), got)
        self.assertEqual(got, client.load(self.file))
        out = io.StringIO()
        with redirect_stdout(out):
            client.show(got)
        self.assertIn("reversed visibility/user/0/board", out.getvalue())
        self.assertIn("With JSON held visibility/user/0/user", out.getvalue())

    def test_invalid_run(self):
        for rows in (
            self.replies[:-1],
            self.replies[::-1],
            self.replies * 2,
            [self.replies[0]] * 16,
        ):
            self.assertRaises(
                ValueError,
                client.validate,
                {"replies": rows, "config": self.cfg},
                self.cfg,
            )
        for port in (0, -1, 65536, False, "localhost"):
            self.assertRaises(ValueError, client.config, "x", port, None)
        for name in (None, " ", ""):
            self.assertRaises(ValueError, client.config, name, 8080, None)
        self.assertRaises(ValueError, client.config, "x", 8080, "other")
        v.r.save(
            self.file,
            {"replies": self.replies, "config": {**self.cfg, "digest": "bad"}},
        )
        self.assertRaises(ValueError, client.load, self.file)

    def test_complete_run(self):
        cfg = client.config("Local model", 8001, None)
        replies = [
            {k: x[k] for k in ("id", "text", "finish")} for x in sample(qs=v.ITEMS)
        ]
        v.r.save(self.file, {"config": cfg, "replies": replies})
        self.assertEqual(d.summarize(client.load(self.file))["exact"]["all"], d.PAIRS)


if __name__ == "__main__":
    unittest.main()
