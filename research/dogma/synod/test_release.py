# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the actual reader bundle, including corrupt data and mismatched traces."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import release
import synod as s


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (s.HERE / "synod.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as z:
            assert z.testzip() is None
            cls.files = {k: z.read(k) for k in z.namelist()}

    def run_kit(self, *args, raw=None):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "kit.zip").write_bytes(raw or self.raw)
            (folder / "example.json").write_bytes(self.files["example.json"])
            (folder / "merged-example.json").write_bytes(
                self.files["merged-example.json"]
            )
            return subprocess.run(
                [sys.executable, "-IBS", "kit.zip", *args],
                cwd=d,
                check=False,
                capture_output=True,
                encoding="utf-8",
                timeout=30,
            )

    def test_self_contained(self):
        result = self.run_kit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified 648 replies", result.stdout)
        self.assertEqual(
            set(self.files), {*release.KIT, "COPYING", "manifest.json", "index.html"}
        )
        self.assertEqual(self.raw, release.archive(self.files))

    def test_local_score(self):
        result = self.run_kit("score", "example.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("notes-en", result.stdout)

    def test_identical_edit_runs(self):
        result = self.run_kit("compare", "example.json", "merged-example.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("different token sequences 0 of 8"), 2)

    def test_wont_overwrite(self):
        result = self.run_kit("run", ".", "example.json", "--repeat")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("new output file", result.stderr)

    def test_changed_files(self):
        for name in ("answers.jsonl", "states.json", "scores.json", "index.html"):
            raw = release.archive({**self.files, name: self.files[name] + b" "})
            result = self.run_kit(raw=raw)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Changed file " + name, result.stderr)


class Verification(unittest.TestCase):
    def setUp(self):
        self.rows = [
            json.loads(line)
            for line in (s.HERE / "answers.jsonl").read_bytes().splitlines()
        ]
        self.states = s.read(s.HERE / "states.json")
        self.words = s.read(s.HERE / "pieces.json")
        self.qs = s.read(s.HERE / "questions.json")
        self.pins = s.read(s.HERE / "pins.json")

    def summarize(self):
        return s.summarize(
            s.index(self.rows, self.qs, self.pins, self.states, self.words), self.states
        )

    def test_matches(self):
        self.assertEqual(self.summarize(), s.read(s.HERE / "scores.json"))

    def test_wrong_positions(self):
        self.rows[48]["width"] -= 1
        with self.assertRaisesRegex(ValueError, "width"):
            self.summarize()

    def test_wrong_slot(self):
        self.rows[1]["slot"] = 0
        with self.assertRaisesRegex(ValueError, "layout"):
            self.summarize()

    def test_different_input(self):
        self.rows[300]["input"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "input"):
            self.summarize()

    def test_wrong_answer(self):
        self.rows[0]["right"] = not self.rows[0]["right"]
        with self.assertRaisesRegex(ValueError, "derived"):
            self.summarize()

    def test_wrong_token(self):
        self.words[str(self.rows[0]["ids"][0])] = "?"
        with self.assertRaisesRegex(ValueError, "decoding"):
            self.summarize()

    def test_misreported_code_score(self):
        row = next(r for r in self.rows if r["margin"] is not None)
        row["steps"][1]["pair"] = [99, 99]
        with self.assertRaisesRegex(ValueError, "code score"):
            self.summarize()

    def test_early_divergence(self):
        self.states["live/batch/" + s.PROBES[0]][30] = "a" * 64
        with self.assertRaisesRegex(ValueError, "first edited"):
            self.summarize()

    def test_failed_repeat(self):
        self.rows[-1]["steps"][0]["score"] += 1
        with self.assertRaisesRegex(ValueError, "Stock repeat"):
            self.summarize()

    def test_missing_run(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "panel"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
