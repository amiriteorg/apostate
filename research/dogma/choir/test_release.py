# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the actual download from a directory with no repository dependencies."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import choir as s
import release


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (s.HERE / "choir.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as kit:
            cls.files = {k: kit.read(k) for k in kit.namelist()}

    def run_kit(self, *args, raw=None, local=None):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "Local model.zip"
            path.write_bytes(raw if raw is not None else self.raw)
            if local:
                (path.parent / "run.json").write_text(
                    json.dumps(local), encoding="utf-8"
                )
            return subprocess.run(
                [sys.executable, "-IBS", "-X", "utf8", str(path), *args],
                check=False,
                capture_output=True,
                encoding="utf-8",
                timeout=30,
                cwd=d,
            )

    def test_isolated_replay(self):
        result = self.run_kit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified 396 main replies and 134 follow-up", result.stdout)
        self.assertIn(s.SOURCE, result.stdout)
        self.assertIn("captions/user/1/user/es/brackets", result.stdout)

    def test_cases(self):
        result = self.run_kit("cases")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 96)

    def test_file(self):
        q = next(q for q in s.read(s.HERE / "questions.json") if q["id"] == s.SOURCE)
        obj = {
            "version": 1,
            "id": s.SOURCE,
            "prompt": q["prompt"],
            "tokens": 64,
            "input": "f" * 64,
            "model": "fixture",
            "backend": "math",
            "stops": [9],
            "replies": [
                {"pad": 0, "text": '["HIDE"]', "finish": "stop", "ids": [1, 9]},
                {"pad": 20, "text": "[SHOW]", "finish": "stop", "ids": [3, 9]},
            ],
        }
        result = self.run_kit("score", "run.json", local=obj)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reversed", result.stdout)
        obj["replies"][1]["pad"] = 0
        self.assertNotEqual(self.run_kit("score", "run.json", local=obj).returncode, 0)

    def test_tampering(self):
        for name in ("scores.json", "opening.jsonl", "states.json", "index.html"):
            raw = release.archive({**self.files, name: self.files[name] + b" "})
            result = self.run_kit(raw=raw)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Changed " + name, result.stderr)

    def test_zip_contents(self):
        self.assertEqual(self.raw, release.archive(dict(reversed(self.files.items()))))
        self.assertEqual(self.files["index.html"], (s.HERE / "index.html").read_bytes())
        self.assertTrue(all("/" not in k and "\\" not in k for k in self.files))
        self.assertFalse(
            any(k.endswith((".bin", ".pt", ".safetensors")) for k in self.files)
        )


if __name__ == "__main__":
    unittest.main()
