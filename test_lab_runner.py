# SPDX-License-Identifier: AGPL-3.0-or-later
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab


class OfflineRunner(unittest.TestCase):
    def test_partition(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab, "ROOT", Path(tmp)):
            for name in ("test_d", "test_c", "test_a", "test_b", "test_e", "notes"):
                (lab.ROOT / (name + ".py")).touch()
            groups = lab.test_groups(4)
            self.assertEqual(len(groups), 3)
            self.assertCountEqual(
                [name for group in groups for name in group[3:]],
                ["test_a", "test_b", "test_c", "test_d", "test_e"],
            )
            (lab.ROOT / "nested").mkdir()
            (lab.ROOT / "nested/__init__.py").touch()
            self.assertEqual(lab.test_groups(4), lab.test_groups(1))
            self.assertEqual(lab.test_groups(1)[0][1:], ("-m", "unittest"))

    def test_failure_is_visible(self):
        failed = subprocess.CompletedProcess([], 3, stdout="bad input")
        with (
            patch("sys.argv", ["lab.py", "-j4"]),
            patch("lab.subprocess.run", return_value=failed),
            contextlib.redirect_stdout(io.StringIO()) as out,
            self.assertRaises(SystemExit) as exc,
        ):
            lab.main()
        self.assertEqual(exc.exception.code, 3)
        self.assertIn("bad input", out.getvalue())
        self.assertNotIn("Passed", out.getvalue())

    def test_invalid_jobs(self):
        with (
            patch("sys.argv", ["lab.py", "-j0"]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as exc,
        ):
            lab.main()
        self.assertEqual(exc.exception.code, 2)
