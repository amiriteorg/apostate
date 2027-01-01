# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the public archive as a user would, with no site packages."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import design as d
import pack


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (d.HERE / "countermand.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as kit:
            cls.files = {k: kit.read(k) for k in kit.namelist()}

    def run_file(self, raw, *args):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "research kit.zip"
            target.write_bytes(raw)
            return subprocess.run(
                [sys.executable, "-IBS", str(target), *args],
                cwd=folder,
                check=False,
                capture_output=True,
                encoding="utf-8",
                timeout=30,
            )

    def test_build(self):
        self.assertEqual(self.raw, pack.archive(dict(reversed(self.files.items()))))
        self.assertEqual(
            self.files["countermand/index.html"], (d.HERE / "index.html").read_bytes()
        )
        self.assertFalse(any(f.endswith(("safetensors", ".pt")) for f in self.files))
        self.assertTrue(
            all(
                not Path(k).is_absolute() and ".." not in Path(k).parts
                for k in self.files
            )
        )

    def test_replay(self):
        result = self.run_file(self.raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("896 full replies", result.stdout)
        self.assertIn("384 additional replies", result.stdout)
        self.assertIn("Passed both transfer and preservation False", result.stdout)

    def test_reject_edited_data(self):
        for name, edit in (
            ("data/new/stock.json", lambda a: a.reverse()),
            ("data/follow/branch.json", lambda a: a.pop()),
            ("data/follow/head.json", lambda a: a[1].update(text="EDITED")),
            ("data/names/checks.json", lambda a: a.update(after=["changed"])),
            ("data/heads.json", lambda a: a.update(selected=-1)),
            ("scores.json", lambda a: a["met"].update(primary=True)),
            ("heads.json", lambda a: a.update(selected=-1)),
        ):
            with self.subTest(name=name):
                key = "countermand/" + name
                data = json.loads(self.files[key])
                edit(data)
                result = self.run_file(
                    pack.archive({**self.files, key: json.dumps(data).encode()})
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Check the kit", result.stderr)

    def test_no_checkpoint(self):
        result = self.run_file(self.raw, "run", "missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing weight files", result.stderr)


if __name__ == "__main__":
    unittest.main()
