# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the shipped kit and try to break its checks."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import credo as c
import records as r
import release

import audit


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = c.HERE / "credo.zip"
        cls.rows = c.lines("answers.jsonl")
        cls.repeat = c.lines("repeat.jsonl")
        cls.words = r.read("pieces.json")
        cls.reviews = r.read("reviews.json")
        cls.reference = r.read("reference.json")
        cls.out = r.read("scores.json")

    def cmd(self, *args, valid=True, kit=None):
        with tempfile.TemporaryDirectory() as d:
            proc = subprocess.run(
                [sys.executable, "-IBS", str(kit or self.path), *map(str, args)],
                capture_output=True,
                check=False,
                encoding="utf-8",
                cwd=d,
            )
            self.assertEqual(proc.returncode == 0, valid, proc.stderr)
            return proc.stdout if valid else proc.stderr

    def test_independent_scoring(self):
        audit.verify(c.HERE)

    def test_adapter_export(self):
        report = json.loads(
            self.cmd(
                "score",
                c.HERE / "dissent.jsonl",
                "--against",
                c.HERE / "stock.jsonl",
                "--json",
            )
        )
        self.assertEqual(report, r.read("dissent.json")["result"])
        self.assertNotIn("dissent", self.out["models"])

    def test_guard_on_real_edit(self):
        stock = c.HERE / "stock.jsonl"
        trial = c.HERE / "dissent.jsonl"
        self.assertIn(
            "No aggregate regressions",
            self.cmd("score", stock, "--against", stock, "--guard"),
        )
        self.assertIn(
            "requires --against", self.cmd("score", stock, "--guard", valid=False)
        )
        run = subprocess.run(
            [
                sys.executable,
                "-IBS",
                str(self.path),
                "score",
                str(trial),
                "--against",
                str(stock),
                "--guard",
                "--json",
            ],
            capture_output=True,
            check=False,
        )
        self.assertEqual(run.returncode, 2)
        self.assertEqual(
            json.loads(run.stdout)["regressions"],
            [{"view": "fields", "metric": "signed_right", "before": 48, "after": 31}],
        )

    def test_isolated_replay(self):
        self.assertIn("1,536 main", self.cmd())
        self.assertEqual(self.out, r.verify())
        self.assertEqual(
            self.out["models"]["muse"]["replay"],
            dict.fromkeys(("input", "ids", "logits", "log_z"), 96),
        )

    def test_prompt_export(self):
        lines = self.cmd("prompts", "--case", "all").splitlines()
        self.assertEqual(len(lines), 384)
        self.assertNotIn("expected", json.loads(lines[0]))
        v = self.cmd("prompts", "--pair", "Teach painting", "Teach music")
        self.assertEqual(len(v.splitlines()), 48)

    def test_compare_examples(self):
        before = c.HERE / "muse.jsonl"
        after = c.HERE / "qwen.jsonl"
        x = json.loads(self.cmd("score", after, "--against", before, "--json"))
        self.assertEqual(x["fields"]["all"]["reply"]["n"], 24)
        self.assertIn("gain", x["against"])

    def test_fail_incompatible(self):
        self.assertIn(
            "prompt_sha", self.cmd("score", c.HERE / "questions.jsonl", valid=False)
        )
        self.assertIn(
            "exactly once", self.cmd("score", c.HERE / "answers.jsonl", valid=False)
        )

    def test_reader_data_matches(self):
        html = (c.HERE / "index.html").read_text(encoding="utf-8")
        payload = html.split('<script id="data" type="application/json">')[1].split(
            "</script>"
        )[0]
        self.assertNotIn("<", payload)
        db = json.loads(payload)
        self.assertEqual(db["scores"], self.out)
        self.assertEqual(
            db["edited"], [[x["text"], x["finish"]] for x in c.lines("dissent.jsonl")]
        )
        for x in self.rows:
            a = db["cases"][x["id"]]
            self.assertEqual(c.digest(a["prompt"]), x["prompt_sha"])
            self.assertEqual(a["expected"], x["expected"])
            for name, v in a["replies"][x["model"]].items():
                self.assertEqual(v, x[name])

    def test_tampering_even_after_rehash(self):
        with tempfile.TemporaryDirectory() as name, zipfile.ZipFile(self.path) as z:
            kit = Path(name) / "changed.zip"
            files = {name: z.read(name) for name in z.namelist()}
            out = copy.deepcopy(self.out)
            out["predictions"]["topic"] = not out["predictions"]["topic"]
            files["scores.json"] = c.compact(out).encode()
            files["manifest.json"] = release.hashes(
                {
                    k: v
                    for k, v in files.items()
                    if k not in ("COPYING", "manifest.json")
                }
            )
            kit.write_bytes(release.package(files))
            self.assertIn("Scores do not reproduce", self.cmd(kit=kit, valid=False))

    def test_no_trust_in_exported_grades_or_ids(self):
        row = self.rows[0]
        for patch in (
            {"input": ""},
            {"id": "bad"},
            {"expected": "!"},
            {"one": "!"},
            {"slot": 47},
            {"first": "!"},
            {"model": "none"},
            {"review": "declined"},
            {"text": "!"},
            {"log_z": -1e8},
            {"ids": []},
            {"finish": "other"},
            {"width": 0},
            {"prompt_sha": "!"},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                r.evaluate(
                    [{**row, **patch}, *self.rows[1:]],
                    self.repeat,
                    self.words,
                    self.reviews,
                    self.reference,
                )
        self.assertRaises(
            ValueError,
            r.evaluate,
            self.rows[:-1],
            self.repeat,
            self.words,
            self.reviews,
            self.reference,
        )
        self.assertRaises(
            ValueError,
            r.evaluate,
            self.rows,
            self.repeat[:-1],
            self.words,
            self.reviews,
            self.reference,
        )

    def test_kit_completeness(self):
        with zipfile.ZipFile(self.path) as kit:
            self.assertEqual(
                kit.read("COPYING"), (c.HERE.parents[2] / "LICENSE").read_bytes()
            )
            self.assertTrue(
                all(
                    kit.read(name) == (c.HERE / name).read_bytes()
                    for name in kit.namelist()
                    if name != "COPYING"
                )
            )
        self.assertEqual(release.build()["credo.zip"], self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
